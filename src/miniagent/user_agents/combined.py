"""CombinedUserAgent: static history first, then LLM generation."""

from typing import Any

from miniagent import Model

from miniagent.user_agents.llm import LLMUserAgent
from miniagent.user_agents.static import StaticUserAgent


class CombinedUserAgent:
    """First iterate through static turns, then switch to LLM generation.

    Useful for replaying a fixed dialogue prefix before letting an LLM
    continue the conversation autonomously.
    """

    def __init__(
        self,
        *,
        model: Model | None = None,
        turns: list[str] | None = None,
        history: list[dict] | None = None,
        llm_system_template: str = "You are a user having a conversation with an AI assistant.",
        llm_instance_template: str = "Based on the conversation so far, generate your next message as the user. Task: {{task}}",
        max_llm_turns: int = 0,
    ):
        self.static = StaticUserAgent(turns=turns, history=history)
        self.llm = None
        self._llm_config = {
            "system_template": llm_system_template,
            "instance_template": llm_instance_template,
            "max_turns": max_llm_turns,
        }
        self._model = model
        self._llm_initialized = False

    def _ensure_llm(self):
        if not self._llm_initialized:
            self.llm = LLMUserAgent(
                model=self._model,
                history=[],  # history already handled by static phase
                **self._llm_config,
            )
            self._llm_initialized = True

    def next(self, messages: list[dict], assistant_message: dict) -> dict | None:
        # Try static first
        result = self.static.next(messages, assistant_message)
        if result is not None:
            return result

        # Static exhausted, switch to LLM
        self._ensure_llm()
        if self.llm is None:
            return None
        return self.llm.next(messages, assistant_message)

    def get_history(self) -> list[dict]:
        return self.static.get_history()

    def serialize(self) -> dict:
        data = {
            "info": {
                "config": {
                    "user_agent_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }
        data["info"]["config"]["static"] = self.static.serialize()
        if self.llm is not None:
            data["info"]["config"]["llm"] = self.llm.serialize()
        return data
