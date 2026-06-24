"""User agent implementations for multi-turn dialogue scenarios.

UserAgent provides the "user side" of a conversation — generating the next
user message after each assistant reply. This is orthogonal to Environment
(which provides tool execution results).

Three implementations:
- StaticUserAgent: iterate through a fixed list of user messages
- LLMUserAgent: use an independent Model to generate user messages
- CombinedUserAgent: static history first, then LLM generation
"""

import copy
import importlib
from typing import Any, Protocol

from miniagent import Model


class UserAgent(Protocol):
    """Protocol for user agents that provide the next user message in a dialogue."""

    def next(self, messages: list[dict], assistant_message: dict) -> dict | None:
        """Return the next user message given the conversation history and last assistant reply.

        Returns None to signal the user has no more input (conversation should end).
        """
        ...

    def get_history(self) -> list[dict]:
        """Return pre-loaded dialogue history (if any) to initialize the conversation."""
        ...

    def serialize(self) -> dict: ...


_USER_AGENT_MAPPING = {
    "static": "miniagent.user_agents.static.StaticUserAgent",
    "llm": "miniagent.user_agents.llm.LLMUserAgent",
    "combined": "miniagent.user_agents.combined.CombinedUserAgent",
}


def get_user_agent_class(spec: str) -> type:
    full_path = _USER_AGENT_MAPPING.get(spec, spec)
    try:
        module_name, class_name = full_path.rsplit(".", 1)
        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    except (ValueError, ImportError, AttributeError):
        msg = f"Unknown user agent type: {spec} (resolved to {full_path}, available: {_USER_AGENT_MAPPING})"
        raise ValueError(msg)


def get_user_agent(config: dict, model: Model | None = None) -> UserAgent | None:
    """Create a UserAgent from config. Returns None if config is empty."""
    if not config:
        return None
    config = copy.deepcopy(config)
    agent_type = config.pop("type", "static")
    agent_class = get_user_agent_class(agent_type)
    if agent_type in ("llm", "combined"):
        return agent_class(model=model, **config)
    return agent_class(**config)
