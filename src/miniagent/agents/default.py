"""Basic agent class. See https://mini-agent.com/latest/advanced/control_flow/ for visual explanation
or https://minimal-agent.com for a tutorial on the basic building principles.
"""

import json
import logging
import traceback
from pathlib import Path

from jinja2 import StrictUndefined, Template
from pydantic import BaseModel

from miniagent import Environment, Model, __version__
from miniagent.exceptions import InterruptAgentFlow, LimitsExceeded
from miniagent.utils.serialize import recursive_merge


class AgentConfig(BaseModel):
    """Check the config files in miniagent/config for example settings."""

    system_template: str
    """Template for the system message (the first message)."""
    instance_template: str
    """Template for the first user message specifying the task (the second message overall)."""
    step_limit: int = 0
    """Maximum number of steps the agent can take."""
    cost_limit: float = 3.0
    """Stop agent after exceeding (!) this cost."""
    output_path: Path | None = None
    """Save the trajectory to this path."""
    termination: dict = {}
    """Termination configuration.
    {} = use environment's _check_finished (default, backward compatible).
    {"type": "max_turns"} = stop after step_limit turns (handled by step_limit + LimitsExceeded).
    {"type": "keyword", "keyword": "DONE"} = stop when model output contains the keyword.
    """


class DefaultAgent:
    def __init__(
        self,
        model: Model,
        env: Environment,
        *,
        user_agent=None,
        config_class: type = AgentConfig,
        **kwargs,
    ):
        """See the `AgentConfig` class for permitted keyword arguments."""
        self.config = config_class(**kwargs)
        self.messages: list[dict] = []
        self.model = model
        self.env = env
        self.user_agent = user_agent
        if hasattr(env, "set_get_messages"):
            env.set_get_messages(lambda: self.messages)
        # 模式驱动工具：环境声明工具 → 传播到模型配置
        if hasattr(env, "get_tools") and model.config.tools is None:
            model.config.tools = env.get_tools()
        self.extra_template_vars = {}
        self.logger = logging.getLogger("agent")
        self.cost = 0.0
        self.n_calls = 0
        self._query_messages_log: list[list[dict]] = []

    def get_template_vars(self, **kwargs) -> dict:
        return recursive_merge(
            self.config.model_dump(),
            self.env.get_template_vars(),
            self.model.get_template_vars(),
            {"n_model_calls": self.n_calls, "model_cost": self.cost},
            self.extra_template_vars,
            kwargs,
        )

    def _render_template(self, template: str) -> str:
        return Template(template, undefined=StrictUndefined).render(**self.get_template_vars())

    def add_messages(self, *messages: dict) -> list[dict]:
        self.logger.debug(messages)  # set log level to debug to see
        self.messages.extend(messages)
        return list(messages)

    def handle_uncaught_exception(self, e: Exception) -> list[dict]:
        return self.add_messages(
            self.model.format_message(
                role="exit",
                content=str(e),
                extra={
                    "exit_status": type(e).__name__,
                    "submission": "",
                    "exception_str": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
        )

    def run(self, task: str = "", **kwargs) -> dict:
        """Run step() until agent is finished. Returns dictionary with exit_status, submission keys."""
        self.extra_template_vars |= {"task": task, **kwargs}
        self.messages = []

        # Initialize with system message
        self.add_messages(
            self.model.format_message(role="system", content=self._render_template(self.config.system_template)),
        )

        # Pre-load dialogue history from user_agent (if any), after system message
        if self.user_agent is not None:
            history = self.user_agent.get_history()
            if history:
                self.add_messages(*history)

        # First user message (task)
        self.add_messages(
            self.model.format_message(role="user", content=self._render_template(self.config.instance_template)),
        )
        while True:
            try:
                self.step()
            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
            except Exception as e:
                self.handle_uncaught_exception(e)
                raise
            finally:
                self.save(self.config.output_path)
            if self.messages[-1].get("role") == "exit":
                break
        return self.messages[-1].get("extra", {})

    def step(self) -> list[dict]:
        """Query the LM, execute actions, optionally get next user message."""
        message = self.query()
        self.execute_actions(message)
        self._check_termination()
        self._get_next_user_message(message)
        return []

    def _get_next_user_message(self, assistant_message: dict):
        """Get next user message from user_agent (if configured).

        When no user_agent is configured and the assistant didn't produce any
        actions (pure text reply), the conversation naturally ends — there's
        nothing left to do.

        Special case for instruction tracing (tool call without content):
        If the assistant only made a tool call but has no content (no answer yet),
        skip adding the next user message. The agent should step() again to get
        the actual answer content before proceeding to the next turn.
        """
        # Check: pure tool call message with no answer content yet
        has_tool_calls = bool(assistant_message.get("tool_calls"))
        has_content = bool(assistant_message.get("content"))
        if has_tool_calls and not has_content:
            # Tool call only, no answer yet - skip adding next user message
            # Agent will step() again to generate the actual answer
            return

        if self.user_agent is None:
            actions = assistant_message.get("extra", {}).get("actions", [])
            if not actions:
                content = assistant_message.get("content", "")
                raise InterruptAgentFlow(
                    {
                        "role": "exit",
                        "content": content,
                        "extra": {"exit_status": "NoActionsDone", "submission": content},
                    }
                )
            return
        user_msg = self.user_agent.next(self.messages, assistant_message)
        if user_msg is None:
            raise InterruptAgentFlow(
                {
                    "role": "exit",
                    "content": "UserAgent exhausted",
                    "extra": {"exit_status": "UserAgentExhausted", "submission": ""},
                }
            )
        self.add_messages(user_msg)

    def _check_termination(self):
        """Check if the agent should terminate based on termination config."""
        if not self.config.termination:
            return
        term_type = self.config.termination.get("type", "")
        if term_type == "keyword":
            keyword = self.config.termination.get("keyword", "")
            if not keyword:
                return
            for msg in reversed(self.messages):
                if msg.get("role") == "assistant":
                    content = msg.get("content", "") or ""
                    if keyword in content:
                        raise InterruptAgentFlow(
                            {
                                "role": "exit",
                                "content": content,
                                "extra": {"exit_status": "KeywordTerminated", "submission": content},
                            }
                        )
                    break

    def query(self) -> dict:
        """Query the model and return model messages. Override to add hooks."""
        if 0 < self.config.step_limit <= self.n_calls or 0 < self.config.cost_limit <= self.cost:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        self.n_calls += 1
        query_messages = self.messages
        # Optional env hook: allows method-specific context construction
        # (e.g., memory injection) without changing core message storage.
        if hasattr(self.env, "prepare_model_messages"):
            query_messages = self.env.prepare_model_messages(self.messages, self.get_template_vars())
        # Environments in "default" auto-mode set _suppress_tools=True
        # so the model doesn't try to call tools it doesn't need to.
        suppress = self.env.get_template_vars().get("_suppress_tools", False)
        self._query_messages_log.append(query_messages)
        message = self.model.query(query_messages, _suppress_tools=suppress)
        self.cost += message.get("extra", {}).get("cost", 0.0)
        self.add_messages(message)
        if hasattr(self.env, "on_model_response"):
            self.env.on_model_response(self.messages, message)
        return message

    def execute_actions(self, message: dict) -> list[dict]:
        """Execute actions in message, add observation messages, return them."""
        outputs = [self.env.execute(action) for action in message.get("extra", {}).get("actions", [])]
        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))

    def serialize(self, *extra_dicts) -> dict:
        """Serialize agent state to a json-compatible nested dictionary for saving."""
        last_message = self.messages[-1] if self.messages else {}
        last_extra = last_message.get("extra", {})
        agent_data = {
            "info": {
                "model_stats": {
                    "instance_cost": self.cost,
                    "api_calls": self.n_calls,
                },
                "config": {
                    "agent": self.config.model_dump(mode="json"),
                    "agent_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
                "mini_version": __version__,
                "exit_status": last_extra.get("exit_status", ""),
                "submission": last_extra.get("submission", ""),
            },
            "messages": self.messages,
            "query_messages": self._query_messages_log,
            "trajectory_format": "mini-agent-1.1",
        }
        extra_serialized = [self.model.serialize(), self.env.serialize()]
        if self.user_agent is not None:
            extra_serialized.append(self.user_agent.serialize())
        return recursive_merge(agent_data, *extra_serialized, *extra_dicts)

    def save(self, path: Path | None, *extra_dicts) -> dict:
        """Save the trajectory of the agent to a file if path is given. Returns full serialized data.
        You can pass additional dictionaries with extra data to be (recursively) merged into the output data.
        """
        data = self.serialize(*extra_dicts)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2))
        return data
