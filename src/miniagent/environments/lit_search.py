"""Literature search environment: wraps searchKnowledgeChunks and fetchPaperInfo APIs.

Provides two tools for the LLM:
  - search_papers: search for paper fragments from multiple collections
  - fetch_paper: retrieve full text of a specific paper by doc_id

Best practices (from 290-request parameter testing) are baked in:
  - retrieval_mode defaults to "keyword" for Chinese, "hybrid" for English
  - enable_rerank auto-enabled only for English + journal/conference + non-keyword mode
  - filters require array syntax {"field": [val1, val2]}
  - score_threshold is not functional server-side, so we filter client-side
"""

import json
import os
import time
from typing import Any

import requests
from pydantic import BaseModel


# ── API config ──────────────────────────────────────────────────────────────

BASE_URL = os.environ.get("SEARCH_API_BASE_URL", "http://hyret.sticloud.cn")
API_KEY = os.environ.get("SEARCH_API_KEY", "sk-feiaENRuDb6eUP2a6393eedf55d6-6718-d070")
API_HEADERS = {"Content-Type": "application/json", "apikey": API_KEY}
SEARCH_PATH = "/api/v1/searchKnowledgeChunks"
FETCH_PATH = "/api/paper/fetchPaperInfo"

# Collections that support rerank (English only)
_RERANK_OK_COLLECTIONS = {"journal", "conference"}


# ── Helpers ─────────────────────────────────────────────────────────────────

def _has_chinese(text: str) -> bool:
    return any("一" <= c <= "鿿" for c in text)


def _is_valid_collection(col: str) -> bool:
    return col in {"journal", "conference", "thesis", "report", "patent", "standard", "techupdates"}


# ── Tool schemas (OpenAI function-calling format) ──────────────────────────

SEARCH_PAPERS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_papers",
        "description": (
            "Search for academic paper fragments (chunks) from literature databases. "
            "Supports Chinese and English queries. Returns matching text fragments with "
            "metadata (title, abstract, keywords, authors, year, journal).\n\n"
            "Collections: journal, conference, thesis, report, patent, standard, techupdates.\n"
            "For academic research, use 'journal' and 'conference'. "
            "For latest tech news, use 'techupdates'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query. Use 2-4 key terms for best results. Supports Chinese and English. Examples: 'transformer attention mechanism', '大语言模型 推理能力'.",
                },
                "collection": {
                    "type": "string",
                    "enum": ["journal", "conference", "thesis", "report", "patent", "standard", "techupdates"],
                    "description": "Literature collection type. Default: journal.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of fragments to return. Default: 5. Range: 1-50.",
                },
                "year_filter": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Filter by publication year. Example: [2023, 2024]. Only works for journal, conference, thesis.",
                },
            },
            "required": ["query"],
        },
    },
}

FETCH_PAPER_TOOL = {
    "type": "function",
    "function": {
        "name": "fetch_paper",
        "description": (
            "Retrieve the full text (Markdown) of a specific paper by its doc_id. "
            "Use search_papers first to find relevant papers and their doc_ids, "
            "then call this to get the complete text."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "collection": {
                    "type": "string",
                    "description": "Must match the collection used when searching. Example: 'journal'.",
                },
                "doc_id": {
                    "type": "string",
                    "description": "The paper's unique ID from search results. Example: 'QKLW_a9b6e213ea01e8165f24048c80d53fc8'.",
                },
                "max_length": {
                    "type": "integer",
                    "description": "Truncate full text to this many characters. Default: 5000. Set higher for detailed reading.",
                },
            },
            "required": ["collection", "doc_id"],
        },
    },
}

# Also keep bash for general commands
from miniagent.models.utils.actions_toolcall import BASH_TOOL


# ── Config ──────────────────────────────────────────────────────────────────

class LitSearchConfig(BaseModel):
    base_url: str = BASE_URL
    api_key: str = API_KEY
    timeout: int = 30
    default_top_k: int = 5
    default_collection: str = "journal"


# ── Environment ─────────────────────────────────────────────────────────────

class LitSearchEnvironment:
    """Literature search environment exposing search_papers and fetch_paper tools."""

    def __init__(self, *, config_class: type = LitSearchConfig, **kwargs):
        self.config = config_class(**kwargs)

    def get_tools(self) -> list[dict]:
        return [SEARCH_PAPERS_TOOL, FETCH_PAPER_TOOL, BASH_TOOL]

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        tool_name = action.get("tool", "bash")

        if tool_name == "bash":
            # Delegate to local execution for bash
            import subprocess
            command = action.get("command", "")
            try:
                result = subprocess.run(
                    command, shell=True, text=True, cwd=cwd,
                    timeout=timeout or self.config.timeout,
                    encoding="utf-8", errors="replace",
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                return {"output": result.stdout, "returncode": result.returncode, "exception_info": ""}
            except Exception as e:
                raw = getattr(e, "output", "")
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                return {"output": raw or "", "returncode": -1, "exception_info": str(e)}

        args = action.get("args", {})
        if tool_name == "search_papers":
            return self._exec_search(args)
        if tool_name == "fetch_paper":
            return self._exec_fetch(args)

        return {"output": f"Unknown tool: {tool_name}", "returncode": 1, "exception_info": ""}

    def _action_to_command(self, action: dict) -> str:
        """Generate a human-readable command string from an action for InteractiveAgent confirmation."""
        tool_name = action.get("tool", "bash")
        if tool_name == "bash":
            return action.get("command", "")
        args = action.get("args", {})
        args_str = json.dumps(args, ensure_ascii=False)
        return f"{tool_name}({args_str})"

    # ── search_papers ────────────────────────────────────────────────────

    def _exec_search(self, args: dict) -> dict[str, Any]:
        query = args.get("query", "")
        collection = args.get("collection", self.config.default_collection)
        top_k = min(args.get("top_k", self.config.default_top_k), 50)
        year_filter = args.get("year_filter")

        if not query:
            return {"output": "Error: query is required.", "returncode": 1, "exception_info": ""}

        is_cn = _has_chinese(query)
        retrieval_mode = "keyword" if is_cn else "hybrid"
        enable_rerank = not is_cn and collection in _RERANK_OK_COLLECTIONS and retrieval_mode != "keyword"

        payload = {
            "query": query,
            "collection": collection,
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
            "enable_rerank": enable_rerank,
            "score_threshold": 0.0,
            "retrieval_config": 200,
        }
        if year_filter:
            payload["filters"] = {"year": year_filter}

        url = self.config.base_url.rstrip("/") + SEARCH_PATH
        headers = {"Content-Type": "application/json", "apikey": self.config.api_key}

        try:
            t0 = time.time()
            resp = requests.post(url, headers=headers, json=payload, timeout=self.config.timeout)
            resp.raise_for_status()
            body = resp.json()
            elapsed = time.time() - t0

            data = body.get("data")
            if data is None:
                err_msg = body.get("msg", "Unknown error")
                return {"output": f"API error: {err_msg}", "returncode": 1, "exception_info": ""}

            results = data.get("results") or []
            total = data.get("total", 0)

            # Format results for LLM consumption
            formatted = [f"Found {total} results ({len(results)} returned, {elapsed:.2f}s, mode={retrieval_mode}, rerank={enable_rerank}):\n"]

            for i, item in enumerate(results, 1):
                meta = item.get("metadata") or {}
                formatted.append(f"--- Result {i} (score={item.get('score', 0):.4f}) ---")
                formatted.append(f"doc_id: {item.get('doc_id', 'N/A')}")
                if meta.get("title"):
                    formatted.append(f"title: {meta['title']}")
                if meta.get("abstract"):
                    abs_text = meta["abstract"][:300]
                    formatted.append(f"abstract: {abs_text}{'...' if len(meta['abstract']) > 300 else ''}")
                if meta.get("keywords"):
                    formatted.append(f"keywords: {', '.join(meta['keywords'][:5])}")
                if meta.get("authors"):
                    formatted.append(f"authors: {', '.join(meta['authors'][:3])}")
                if meta.get("journal"):
                    formatted.append(f"journal: {meta['journal']}")
                if meta.get("year"):
                    formatted.append(f"year: {meta['year']}")
                # Show a snippet of the content
                content = item.get("content_text", "")
                if content:
                    snippet = content[:200].replace("\n", " ")
                    formatted.append(f"snippet: {snippet}...")
                formatted.append("")

            return {"output": "\n".join(formatted), "returncode": 0, "exception_info": ""}

        except requests.Timeout:
            return {"output": "API timeout. Try again with a simpler query or disable rerank.", "returncode": 1, "exception_info": "Timeout"}
        except Exception as e:
            return {"output": f"API error: {e}", "returncode": 1, "exception_info": str(e)}

    # ── fetch_paper ──────────────────────────────────────────────────────

    def _exec_fetch(self, args: dict) -> dict[str, Any]:
        collection = args.get("collection", "")
        doc_id = args.get("doc_id", "")
        max_length = args.get("max_length", 5000)

        if not collection or not doc_id:
            return {"output": "Error: collection and doc_id are required.", "returncode": 1, "exception_info": ""}

        url = self.config.base_url.rstrip("/") + FETCH_PATH
        headers = {"Content-Type": "application/json", "apikey": self.config.api_key}
        payload = {"collection": collection, "doc_id": doc_id}

        try:
            t0 = time.time()
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            body = resp.json()
            elapsed = time.time() - t0

            data = body.get("data")
            if data is None:
                return {"output": f"API error: {body.get('msg', 'Unknown error')}", "returncode": 1, "exception_info": ""}

            full_text = data.get("full_text", "")
            if not full_text:
                return {"output": "No full text available for this paper.", "returncode": 0, "exception_info": ""}

            truncated = len(full_text) > max_length
            text = full_text[:max_length] if truncated else full_text

            header = f"Full text of {doc_id} (collection={collection}, {len(full_text)} chars, {elapsed:.2f}s)"
            if truncated:
                header += f" — showing first {max_length} chars"
            header += ":\n\n"

            return {"output": header + text, "returncode": 0, "exception_info": ""}

        except Exception as e:
            return {"output": f"API error: {e}", "returncode": 1, "exception_info": str(e)}

    # ── Environment interface ────────────────────────────────────────────

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return {"lit_search_base_url": self.config.base_url}

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }
