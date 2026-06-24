"""LLMUserAgent: use an independent Model instance to generate user messages."""

import time
from typing import Any

from miniagent import Model


class LLMUserAgent:
    """Generate user messages using an independent LLM.

    The model's system prompt should instruct it to role-play as a user.
    Cost is tracked independently from the assistant agent.
    """

    def __init__(
        self,
        *,
        model: Model | None = None,
        system_template: str = "You are a user having a conversation with an AI assistant.",
        instance_template: str = "Based on the conversation so far, generate your next message as the user. Task: {{task}}",
        history: list[dict] | None = None,
        max_turns: int = 0,
    ):
        if model is None:
            raise ValueError("LLMUserAgent requires a model instance")
        self.model = model
        self.system_template = system_template
        self.instance_template = instance_template
        self.history = history or []
        self.max_turns = max_turns
        self._turn_count = 0
        self._cost = 0.0
        self._n_calls = 0

    def next(self, messages: list[dict], assistant_message: dict) -> dict | None:
        if 0 < self.max_turns <= self._turn_count:
            return None
        self._turn_count += 1

        # Build prompt for user model
        from jinja2 import Template
        task = ""
        for msg in messages:
            if msg.get("role") == "user" and msg.get("content"):
                task = msg["content"]
                break

        user_prompt = Template(self.instance_template).render(task=task)

        # Construct messages for user model
        user_messages = [
            {"role": "system", "content": self.system_template},
        ]
        # Include conversation history (trimmed)
        for msg in messages:
            role = msg.get("role", "")
            if role in ("user", "assistant"):
                user_messages.append({"role": role, "content": msg.get("content", "")})

        user_messages.append({"role": "user", "content": user_prompt})

        response = self.model.query(user_messages)
        cost = response.get("extra", {}).get("cost", 0.0)
        self._cost += cost
        self._n_calls += 1

        content = response.get("content", "") or ""
        if not content:
            return None

        return {"role": "user", "content": content}

    def get_history(self) -> list[dict]:
        return list(self.history)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "user_agent_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                    "user_model_cost": self._cost,
                    "user_model_calls": self._n_calls,
                    "turns_generated": self._turn_count,
                }
            }
        }
