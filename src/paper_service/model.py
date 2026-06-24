"""Streaming LLM model extending LitellmModel for SSE support."""

import json
import logging
import time
from collections.abc import Generator

import litellm

from miniagent.models.litellm_model import LitellmModel
from miniagent.models.utils.actions_toolcall import parse_toolcall_actions

logger = logging.getLogger("paper_service.model")


class _FakeFunction:
    """Mimics litellm's function call object."""

    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    """Mimics litellm's tool call object for parse_toolcall_actions()."""

    def __init__(self, id: str, name: str, arguments: str):
        self.id = id
        self.function = _FakeFunction(name, arguments)


class StreamingLitellmModel(LitellmModel):
    """LitellmModel that can yield streaming chunks while still producing
    a final message compatible with DefaultAgent's expectations.
    """

    def query_stream(
        self, messages: list[dict], **kwargs
    ) -> Generator[dict, None, dict]:
        """Streaming variant of query().

        Yields SSE-compatible event dicts:
          {"type": "text_delta", "content": "..."}
          {"type": "tool_call_name", "tool_call_id": "...", "name": "..."}
          {"type": "tool_call_args_delta", "tool_call_id": "...", "delta": "..."}

        Returns (via generator return value) the final message dict in the
        same format as LitellmModel.query().
        """
        suppress = kwargs.pop("_suppress_tools", False)
        tools_to_send = None if suppress else self._get_tools()
        api_kwargs = {**self.config.model_kwargs, **kwargs}
        if tools_to_send is not None:
            api_kwargs["tools"] = tools_to_send

        prepared_messages = self._prepare_messages_for_api(messages)

        response = litellm.completion(
            model=self.config.model_name,
            messages=prepared_messages,
            stream=True,
            **api_kwargs,
        )

        # Accumulate the full response
        content_parts: list[str] = []
        tool_calls_acc: dict[int, dict] = {}  # {index: {id, name, arguments_str}}

        for chunk in response:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            # Text content delta
            if delta.content:
                content_parts.append(delta.content)
                yield {"type": "text_delta", "content": delta.content}

            # Tool call deltas
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_acc:
                        tool_calls_acc[idx] = {
                            "id": tc_delta.id or "",
                            "name": "",
                            "arguments_str": "",
                        }
                    if tc_delta.id:
                        tool_calls_acc[idx]["id"] = tc_delta.id
                    if tc_delta.function and tc_delta.function.name:
                        tool_calls_acc[idx]["name"] = tc_delta.function.name
                        yield {
                            "type": "tool_call_name",
                            "tool_call_id": tool_calls_acc[idx]["id"],
                            "name": tc_delta.function.name,
                        }
                    if tc_delta.function and tc_delta.function.arguments:
                        tool_calls_acc[idx]["arguments_str"] += (
                            tc_delta.function.arguments
                        )
                        yield {
                            "type": "tool_call_args_delta",
                            "tool_call_id": tool_calls_acc[idx]["id"],
                            "delta": tc_delta.function.arguments,
                        }

        # Build the final message in the same format as parent query()
        full_content = "".join(content_parts)

        # Reconstruct tool call objects for parse_toolcall_actions
        reconstructed_tool_calls = []
        for idx in sorted(tool_calls_acc.keys()):
            tc = tool_calls_acc[idx]
            reconstructed_tool_calls.append(
                _FakeToolCall(tc["id"], tc["name"], tc["arguments_str"])
            )

        # Parse actions using parent's logic
        actions = self._parse_streaming_actions(reconstructed_tool_calls)

        message: dict = {
            "role": "assistant",
            "content": full_content or None,
        }

        # Add tool_calls if present (needed for format_observation_messages)
        if reconstructed_tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in reconstructed_tool_calls
            ]

        message["extra"] = {
            "actions": actions,
            "cost": 0.0,
            "timestamp": time.time(),
        }

        return message

    def _parse_streaming_actions(self, tool_calls: list) -> list[dict]:
        """Parse reconstructed tool calls into action dicts."""
        if not tool_calls:
            return []

        # Only text, no tool calls
        if not tool_calls and self.config.tools is not None and len(self.config.tools) == 0:
            return []

        try:
            return parse_toolcall_actions(
                tool_calls,
                format_error_template=self.config.format_error_template,
                known_tools=self._get_known_tool_names(),
            )
        except Exception:
            # If parsing fails, return empty — agent will handle gracefully
            logger.warning("Failed to parse streaming tool calls", exc_info=True)
            return []
