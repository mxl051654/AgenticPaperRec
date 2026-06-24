from typing import Any

from pydantic import BaseModel


class NoopEnvironmentConfig(BaseModel):
    pass


class NoopEnvironment:
    """A no-op environment that does nothing. Used for dialogue tasks where no execution is needed."""

    def __init__(self, *, config_class: type = NoopEnvironmentConfig, **kwargs):
        self.config = config_class(**kwargs)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        return {"output": "", "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return {}

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }
