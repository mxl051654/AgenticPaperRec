"""MemoryOS-backed environment wrapper with configurable context construction."""

import copy
import importlib
import logging
import os
import sys
import tempfile
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel

from miniagent.environments import get_environment
from miniagent.models.utils.content_string import get_content_string
from miniagent.utils.serialize import recursive_merge

logger = logging.getLogger(__name__)


def _pick_default_embedding_model() -> str:
    """Prefer local bge models when available."""
    candidates = [
        "/data/hf/BAAI/bge-m3",
        "/data/hf/BAAI/bge-base-en-v1.5",
        "/data/hf/BAAI/bge-large-zh-v1.5",
        "BAAI/bge-m3",
    ]
    for c in candidates:
        if c.startswith("/") and os.path.isdir(c):
            return c
        if not c.startswith("/"):
            return c
    return "BAAI/bge-m3"


class MemoryosEnvironmentConfig(BaseModel):
    """Configuration for MemoryOS environment."""

    base_environment: dict = {}
    base_environment_default_type: str = "noop"

    injection_mode: Literal["append_user", "prepend_system"] = "append_user"
    retrieval_top_k: int = 3
    max_memory_entries: int = 200
    min_token_overlap: int = 1
    context_header: str = "Relevant conversation memory"

    user_id: str = "miniagent_user"
    assistant_id: str = "miniagent_assistant"
    data_storage_path: str = "./.miniagent/memoryos_data"
    openai_api_key: str = ""
    openai_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    embedding_model_name: str = _pick_default_embedding_model()
    embedding_model_kwargs: dict[str, Any] = {}
    short_term_capacity: int = 10
    mid_term_capacity: int = 2000
    long_term_knowledge_capacity: int = 100
    retrieval_queue_capacity: int = 7
    mid_term_heat_threshold: float = 5.0
    mid_term_similarity_threshold: float = 0.6
    memoryos_local_path: str = "/data/mxl/Mem/baselines/MemoryOS/memoryos-pypi"


class MemoryosEnvironment:
    """Environment wrapper that delegates execution and uses MemoryOS for retrieval/writeback."""

    def __init__(self, *, config_class: type = MemoryosEnvironmentConfig, **kwargs):
        self.config = config_class(**kwargs)
        self.base_env = get_environment(
            self.config.base_environment,
            default_type=self.config.base_environment_default_type,
        )
        self._get_messages: Callable[[], list[dict]] | None = None
        self._ingested_turns = 0
        self._memoryos = self._init_memoryos()

    def set_get_messages(self, fn: Callable[[], list[dict]]) -> None:
        self._get_messages = fn
        if hasattr(self.base_env, "set_get_messages"):
            self.base_env.set_get_messages(fn)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        return self.base_env.execute(action, cwd=cwd, timeout=timeout)

    def prepare_model_messages(self, messages: list[dict], _template_vars: dict | None = None) -> list[dict]:
        self._ingest_memory(messages)
        query = self._extract_latest_user_content(messages)
        if not query or self._memoryos is None:
            return messages
        recalled = self._retrieve(query)
        if not recalled:
            return messages
        memory_block = self._render_memory_block(recalled)
        return self._inject_memory_block(messages, memory_block)

    def on_model_response(self, messages: list[dict], _response: dict) -> None:
        self._ingest_memory(messages)

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        base_vars = self.base_env.get_template_vars(**kwargs)
        return recursive_merge(
            base_vars,
            {
                "memory_entries": self._memory_entry_count(),
                "memory_injection_mode": self.config.injection_mode,
                "memory_backend": "memoryos",
                "memory_embedding_model": self.config.embedding_model_name,
            },
        )

    def serialize(self) -> dict:
        base_data = self.base_env.serialize()
        return recursive_merge(
            base_data,
            {
                "info": {
                    "config": {
                        "memoryos": self.config.model_dump(mode="json"),
                        "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                    }
                },
                "memoryos": {
                    "entries": self._memory_entry_count(),
                    "backend_ready": self._memoryos is not None,
                },
            },
        )

    def _init_memoryos(self):
        Memoryos = self._load_memoryos_class()
        if Memoryos is None:
            logger.warning("MemoryosEnvironment: MemoryOS not available. Falling back to no-memory mode.")
            return None
        api_key = self.config.openai_api_key or os.getenv("OPENAI_API_KEY", "")
        base_url = self.config.openai_base_url or os.getenv("OPENAI_BASE_URL")
        # Use an isolated temp directory per instance to prevent cross-conversation memory leakage
        storage_path = tempfile.mkdtemp(prefix="memoryos_")
        try:
            return Memoryos(
                user_id=self.config.user_id,
                assistant_id=self.config.assistant_id,
                openai_api_key=api_key,
                openai_base_url=base_url,
                data_storage_path=storage_path,
                llm_model=self.config.llm_model,
                embedding_model_name=self.config.embedding_model_name,
                embedding_model_kwargs=self.config.embedding_model_kwargs,
                short_term_capacity=self.config.short_term_capacity,
                mid_term_capacity=self.config.mid_term_capacity,
                long_term_knowledge_capacity=self.config.long_term_knowledge_capacity,
                retrieval_queue_capacity=self.config.retrieval_queue_capacity,
                mid_term_heat_threshold=self.config.mid_term_heat_threshold,
                mid_term_similarity_threshold=self.config.mid_term_similarity_threshold,
            )
        except Exception as e:
            logger.exception("MemoryosEnvironment: Failed to initialize MemoryOS: %s", e)
            return None

    def _load_memoryos_class(self):
        try:
            mod = importlib.import_module("memoryos")
            cls = getattr(mod, "Memoryos", None)
            if cls is not None:
                return cls
        except Exception:
            pass
        local_path = self.config.memoryos_local_path
        if local_path and os.path.isdir(local_path) and local_path not in sys.path:
            sys.path.insert(0, local_path)
        try:
            mod = importlib.import_module("memoryos")
            return getattr(mod, "Memoryos", None)
        except Exception:
            logger.exception("MemoryosEnvironment: Could not import MemoryOS module.")
            return None

    def _ingest_memory(self, messages: list[dict]) -> None:
        if self._memoryos is None or len(messages) <= self._ingested_turns:
            return
        pending_user: str | None = None
        for msg in messages[self._ingested_turns :]:
            role = msg.get("role")
            if role == "user":
                content = get_content_string(msg).strip()
                if content:
                    pending_user = content
            elif role == "assistant" and pending_user:
                answer = get_content_string(msg).strip()
                if answer:
                    try:
                        self._memoryos.add_memory(user_input=pending_user, agent_response=answer)
                    except Exception as e:
                        logger.warning("MemoryosEnvironment: add_memory failed: %s", e)
                    pending_user = None
        self._ingested_turns = len(messages)

    def _retrieve(self, query: str) -> dict[str, Any]:
        try:
            return self._memoryos.retriever.retrieve_context(
                user_query=query,
                user_id=self.config.user_id,
                top_k_sessions=self.config.retrieval_top_k,
                top_k_knowledge=self.config.retrieval_top_k,
            )
        except Exception as e:
            logger.warning("MemoryosEnvironment: retrieve_context failed: %s", e)
            return {}

    @staticmethod
    def _extract_latest_user_content(messages: list[dict]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return get_content_string(msg).strip()
        return ""

    def _render_memory_block(self, recalled: dict[str, Any]) -> str:
        pages = recalled.get("retrieved_pages", []) if recalled else []
        user_kn = recalled.get("retrieved_user_knowledge", []) if recalled else []
        assistant_kn = recalled.get("retrieved_assistant_knowledge", []) if recalled else []
        lines = [f"[{self.config.context_header}]"]
        for idx, page in enumerate(pages[: self.config.retrieval_top_k], start=1):
            lines.append(f"{idx}. User: {page.get('user_input', '')}")
            lines.append(f"   Assistant: {page.get('agent_response', '')}")
        if user_kn:
            lines.append("User knowledge:")
            for item in user_kn[: self.config.retrieval_top_k]:
                lines.append(f"- {item.get('knowledge', '')}")
        if assistant_kn:
            lines.append("Assistant knowledge:")
            for item in assistant_kn[: self.config.retrieval_top_k]:
                lines.append(f"- {item.get('knowledge', '')}")
        return "\n".join(lines)

    def _inject_memory_block(self, messages: list[dict], memory_block: str) -> list[dict]:
        copied = copy.deepcopy(messages)
        if self.config.injection_mode == "prepend_system":
            for msg in copied:
                if msg.get("role") == "system":
                    current = msg.get("content", "")
                    msg["content"] = f"{current}\n\n{memory_block}" if current else memory_block
                    return copied
            copied.insert(0, {"role": "system", "content": memory_block})
            return copied
        for idx in range(len(copied) - 1, -1, -1):
            if copied[idx].get("role") == "user":
                current = copied[idx].get("content", "")
                copied[idx]["content"] = f"{current}\n\n{memory_block}" if current else memory_block
                return copied
        copied.append({"role": "user", "content": memory_block})
        return copied

    def _memory_entry_count(self) -> int:
        if self._memoryos is None:
            return 0
        try:
            return len(self._memoryos.user_long_term_memory.get_user_knowledge())
        except Exception:
            return 0
