"""Parse actions & format observations with toolcalls"""

import json
import time

from jinja2 import StrictUndefined, Template

from miniagent.exceptions import FormatError
from miniagent.models.utils.openai_multimodal import expand_multimodal_content

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute",
                }
            },
            "required": ["command"],
        },
    },
}


def parse_toolcall_actions(
    tool_calls: list, *, format_error_template: str, known_tools: set[str] | None = None
) -> list[dict]:
    """Parse tool calls from the response. Raises FormatError if unknown tool or invalid args.

    Args:
        tool_calls: List of tool call objects from the LLM response.
        format_error_template: Jinja2 template for formatting error messages.
        known_tools: Set of known tool names. None means only "bash" is accepted (backward compat).
    """
    if not tool_calls:
        raise FormatError(
            {
                "role": "user",
                "content": Template(format_error_template, undefined=StrictUndefined).render(
                    error="No tool calls found in the response. Every response MUST include at least one tool call.",
                    actions=[],
                ),
                "extra": {"interrupt_type": "FormatError"},
            }
        )
    actions = []
    for tool_call in tool_calls:
        error_msg = ""
        args = {}
        try:
            args = json.loads(tool_call.function.arguments)
        except Exception as e:
            error_msg += f"Error parsing tool call arguments: {e}."

        tool_name = tool_call.function.name
        if known_tools is None:
            # Backward compat: only bash accepted
            if tool_name != "bash":
                error_msg += f"Unknown tool '{tool_name}'."
            if not isinstance(args, dict) or "command" not in args:
                error_msg += "Missing 'command' argument in bash tool call."
            if error_msg:
                raise FormatError(
                    {
                        "role": "user",
                        "content": Template(format_error_template, undefined=StrictUndefined).render(
                            actions=[], error=error_msg.strip()
                        ),
                        "extra": {"interrupt_type": "FormatError"},
                    }
                )
            actions.append({"command": args["command"], "tool_call_id": tool_call.id})
        else:
            # Multi-tool mode: validate against known set, extract all args
            if tool_name not in known_tools:
                error_msg += f"Unknown tool '{tool_name}'. Known tools: {known_tools}."
            if error_msg:
                raise FormatError(
                    {
                        "role": "user",
                        "content": Template(format_error_template, undefined=StrictUndefined).render(
                            actions=[], error=error_msg.strip()
                        ),
                        "extra": {"interrupt_type": "FormatError"},
                    }
                )
            action = {"tool": tool_name, "args": args, "tool_call_id": tool_call.id}
            # For bash tool, also extract command for backward compat
            if tool_name == "bash" and "command" in args:
                action["command"] = args["command"]
            else:
                # Generate a readable command summary for non-bash tools
                # so InteractiveAgent's execute_actions can access action["command"]
                import json as _json
                action["command"] = f"{tool_name}({_json.dumps(args, ensure_ascii=False)})"
            actions.append(action)
    return actions


def format_toolcall_observation_messages(
    *,
    actions: list[dict],
    outputs: list[dict],
    observation_template: str,
    template_vars: dict | None = None,
    multimodal_regex: str = "",
) -> list[dict]:
    """Format execution outputs into tool result messages."""
    not_executed = {"output": "", "returncode": -1, "exception_info": "action was not executed"}
    padded_outputs = outputs + [not_executed] * (len(actions) - len(outputs))
    results = []
    for action, output in zip(actions, padded_outputs):
        content = Template(observation_template, undefined=StrictUndefined).render(
            output=output, **(template_vars or {})
        )
        msg = {
            "content": content,
            "extra": {
                "raw_output": output.get("output", ""),
                "returncode": output.get("returncode"),
                "timestamp": time.time(),
                "exception_info": output.get("exception_info"),
                **output.get("extra", {}),
            },
        }
        if "tool_call_id" in action:
            msg["tool_call_id"] = action["tool_call_id"]
            msg["role"] = "tool"
        else:
            msg["role"] = "user"  # human issued commands
        if multimodal_regex:
            msg = expand_multimodal_content(msg, pattern=multimodal_regex)
        results.append(msg)
    return results
