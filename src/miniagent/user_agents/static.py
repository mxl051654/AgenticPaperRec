"""StaticUserAgent: iterate through a fixed list of user messages."""


class StaticUserAgent:
    """Iterate through a fixed list of user messages.

    Supports three data formats:
    - turns only: StaticUserAgent(turns=["msg1", "msg2"])
    - with history: StaticUserAgent(turns=[...], history=[{role, content}, ...])
    """

    def __init__(self, turns: list[str] | None = None, history: list[dict] | None = None):
        self.turns = turns or []
        self.history = history or []
        self._index = 0

    def next(self, messages: list[dict], assistant_message: dict) -> dict | None:
        if self._index >= len(self.turns):
            return None
        content = self.turns[self._index]
        self._index += 1
        return {"role": "user", "content": content}

    def get_history(self) -> list[dict]:
        return list(self.history)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "user_agent_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                    "total_turns": len(self.turns),
                    "turns_consumed": self._index,
                    "history_length": len(self.history),
                }
            }
        }
