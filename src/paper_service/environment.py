"""Paper search environment with full API filter support.

Wraps LitSearchEnvironment with:
  - Complete filter parameters per collection type (from 2026-06 API spec)
  - Compact tool schemas to save input tokens
  - Result truncation for 7B model context windows
  - Structured paper list returned alongside the model-facing formatted string
    (so the agent can build a title→metadata map and stream cards without
     re-parsing text)
  - No bash tool (web-safe)
"""

import logging
import re
import time
from typing import Any

import requests
from pydantic import BaseModel

logger = logging.getLogger("paper_service.environment")

# ── Tool schemas ────────────────────────────────────────────────────────────

_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_papers",
        "description": (
            "Search academic papers. Collections: journal, conference, thesis, report, patent, standard, techupdates. "
            "Use specific technical terms. For ML/AI topics add English terms."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query with 2-4 specific terms.",
                },
                "collection": {
                    "type": "string",
                    "enum": ["journal", "conference", "thesis", "report", "patent", "standard", "techupdates"],
                    "description": "Collection type. Default: journal.",
                },
                "retrieval_mode": {
                    "type": "string",
                    "enum": ["keyword", "semantic", "hybrid"],
                    "description": "Retrieval mode. Default: hybrid (BM25+vector, rerank off).",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results. Default: 5.",
                },
                "year_range": {
                    "type": "object",
                    "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}},
                    "description": "Year range filter. E.g. {\"from\": 2023, \"to\": 2025}. Works for journal, conference, thesis.",
                },
                "keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "STRICT AND-match keyword filter — add specific terms to force relevance and cut noise.",
                },
                "authors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Author filter for conference/thesis.",
                },
                "domain": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Domain filter for report/techupdates. E.g. [\"人工智能\"].",
                },
            },
            "required": ["query"],
        },
    },
}

_FETCH_TOOL = {
    "type": "function",
    "function": {
        "name": "fetch_paper",
        "description": "Get full text of a paper by doc_id. Use after search_papers to read details.",
        "parameters": {
            "type": "object",
            "properties": {
                "collection": {"type": "string", "description": "Collection type."},
                "doc_id": {"type": "string", "description": "Paper doc_id from search results."},
                "max_length": {"type": "integer", "description": "Max chars. Default: 2000."},
            },
            "required": ["collection", "doc_id"],
        },
    },
}

_SEARCH_BATCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_batch",
        "description": (
            "Run multiple search queries in PARALLEL, then dedupe & merge results by score. "
            "STRONGLY PREFERRED over search_papers. Two independent levers, use both on purpose: "
            "(1) COVERAGE/RECALL — send 2-4 GENUINELY DIFFERENT query phrasings (CN+EN, method-angle "
            "/ task-angle / dataset-angle); (2) STRICT RELEVANCE — add concrete `keywords` to "
            "force-match and cut noise. Pick `top_k` to widen the net when too few relevant results."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "2-4 DIVERSE query variants for coverage. E.g. [\"大语言模型 LLM agent\", \"智能体 autonomous agent\", \"AI agent tool use\"]. Never repeat an earlier batch's phrasing.",
                },
                "collection": {
                    "type": "string",
                    "enum": ["journal", "conference", "thesis", "report", "patent", "standard", "techupdates"],
                    "description": "Collection type. Rotate across rounds. Default: journal.",
                },
                "retrieval_mode": {
                    "type": "string",
                    "enum": ["keyword", "semantic", "hybrid"],
                    "description": "Retrieval mode for all queries. keyword=BM25, semantic=vector, hybrid=mixed (BM25+vector). Default: hybrid (rerank off).",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Results per query (before merge). RAISE this (8→15→20) when a batch returns too few relevant survivors, to widen recall.",
                },
                "year_range": {
                    "type": "object",
                    "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}},
                    "description": "Year range filter. E.g. {\"from\": 2024, \"to\": 2026}.",
                },
                "keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "STRICT AND-match keyword filter applied to ALL queries — the main DE-NOISE lever. When results are noisy/off-topic, ADD specific terms here (e.g. [\"扩散模型\",\"风格迁移\"]) to force relevance.",
                },
            },
            "required": ["queries"],
        },
    },
}


# ── Config ──────────────────────────────────────────────────────────────────

import os

BASE_URL = os.environ.get("SEARCH_API_BASE_URL", "http://hyret.sticloud.cn")
API_KEY = os.environ.get("SEARCH_API_KEY", "sk-feiaENRuDb6eUP2a6393eedf55d6-6718-d070")
SEARCH_PATH = "/api/v1/searchKnowledgeChunks"
FETCH_PATH = "/api/paper/fetchPaperInfo"


class PaperSearchConfig(BaseModel):
    base_url: str = BASE_URL
    api_key: str = API_KEY
    timeout: int = 30
    default_top_k: int = 5
    default_collection: str = "journal"
    default_retrieval_mode: str | None = None  # if set, OVERRIDES the LLM/auto choice every search
    max_result_chars: int = 1800  # Truncate the model-facing string for 7B models
    enable_rerank: bool = False  # OFF by default: rerank adds ~7s/query (9x slower); model AUDIT filters relevance


# ── Environment ─────────────────────────────────────────────────────────────

class PaperSearchEnvironment:
    """Literature search environment with full filter support."""

    def __init__(self, *, config_class: type = PaperSearchConfig, **kwargs):
        self.config = config_class(**kwargs)
        # Per-run query log for anti-repetition (reset each recommend call)
        self._used_queries: list[str] = []

    def get_tools(self) -> list[dict]:
        # The orchestrated pipeline only ever calls search_batch (the agent
        # tunes its params per round). Narrowing here means the query-gen turn
        # has exactly one tool to choose; the filter turn suppresses tools.
        return [_SEARCH_BATCH_TOOL]

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        tool_name = action.get("tool", "")
        args = action.get("args", {})

        # Record recall queries BEFORE running, so the next model turn can avoid them
        self._record_queries(tool_name, args)
        # Log the actual search params for observability/debugging
        if tool_name in ("search_papers", "search_batch"):
            qs = args.get("queries") if tool_name == "search_batch" else [args.get("query", "")]
            # Log the EFFECTIVE retrieval mode, not the raw args value. The config
            # default (user preference, injected via env_config) overrides whatever
            # mode the model passed in args — see _run_search_raw's
            # `default_retrieval_mode or args.get("retrieval_mode") or "hybrid"`.
            # Logging args.get("retrieval_mode") here previously misled (showed
            # 'hybrid' when the user pref 'keyword' actually won).
            eff_mode = self.config.default_retrieval_mode or args.get("retrieval_mode") or "hybrid"
            logger.info(
                "search | tool=%s collection=%s mode=%s top_k=%s keywords=%s queries=%s",
                tool_name, args.get("collection"), eff_mode,
                args.get("top_k"), args.get("keywords"), [str(q)[:40] for q in (qs or [])],
            )

        _t0 = time.time()
        if tool_name == "search_papers":
            res = self._exec_search(args)
        elif tool_name == "search_batch":
            res = self._exec_search_batch(args)
        elif tool_name == "fetch_paper":
            res = self._exec_fetch(args)
        else:
            return {"output": f"Unknown tool: {tool_name}", "returncode": 1, "exception_info": ""}
        logger.info("tool_done | tool=%s elapsed=%.2fs rc=%s n_papers=%s",
                    tool_name, time.time() - _t0, res.get("returncode"), len(res.get("papers", [])))
        return res

    # ── anti-repetition: track queries & remind the model each turn ───────

    def _record_queries(self, tool_name: str, args: dict) -> None:
        """Normalize and store queries so the agent can avoid repeating them."""
        if tool_name not in ("search_papers", "search_batch"):
            return
        raw = args.get("queries") if tool_name == "search_batch" else [args.get("query", "")]
        for q in raw or []:
            q = str(q or "").strip().lower()
            if q and q not in self._used_queries:
                self._used_queries.append(q)

    def prepare_model_messages(self, messages: list[dict], template_vars: dict) -> list[dict]:
        """Inject a concise 'already-searched, do not repeat' reminder before each
        model turn. Returning a COPY keeps self.messages clean across steps.
        """
        if not self._used_queries:
            return messages
        used = self._used_queries[-20:]  # keep it short
        reminder = (
            "【反重复检查】以下检索查询本轮已发出过，本次 search_batch 的 queries 不得与之重复"
            "（换 collection 不算新查询）；必须改用全新的术语组合/同义词/英文/方法或数据集视角：\n- "
            + "\n- ".join(used)
        )
        # NOTE: appended as 'user' (not 'system'). Some OpenAI-compatible
        # endpoints (e.g. sticloud / Qwen3.5) reject a system message anywhere
        # but the very first position; a mid-conversation user note still reads
        # as an instruction to the model.
        return list(messages) + [{"role": "user", "content": reminder}]

    # ── shared retrieval payload builder ─────────────────────────────────

    def _build_payload(self, args: dict, query: str, collection: str, top_k: int,
                       retrieval_mode: str, enable_rerank: bool) -> dict[str, Any]:
        """Build the HTTP payload for one search query, mapping per-collection
        filter fields. Shared by single + batch search.
        """
        payload: dict[str, Any] = {
            "query": query,
            "collection": collection,
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
            "enable_rerank": enable_rerank,
            "score_threshold": 0.0,
            "retrieval_config": 200,
        }

        # Build filters from args
        filters: dict[str, Any] = {}
        # Map year_range to the correct per-collection date field:
        #   journal/conference/thesis → year_range
        #   report → publish_date_range (dates) ; patent → application_year_range
        #   standard → publish_date_range ; techupdates → time_range (dates)
        yr = args.get("year_range")
        if yr:
            yf, yt = yr.get("from"), yr.get("to")
            if collection in ("journal", "conference", "thesis"):
                filters["year_range"] = {"from": yf, "to": yt}
            elif collection == "patent":
                filters["application_year_range"] = {"from": yf, "to": yt}
            elif collection in ("report", "standard"):
                filters["publish_date_range"] = {
                    "from": f"{yf}-01-01" if yf else None,
                    "to": f"{yt}-12-31" if yt else None,
                }
            elif collection == "techupdates":
                filters["time_range"] = {
                    "from": f"{yf}-01-01" if yf else None,
                    "to": f"{yt}-12-31" if yt else None,
                }
        if args.get("keywords"):
            filters["keywords"] = args["keywords"]
        if args.get("authors"):
            filters["authors"] = args["authors"]
        if args.get("domain"):
            filters["domain"] = args["domain"]
        # Also pass through any extra filters from LLM
        for key in ("degree_type", "institution", "major", "conference_name",
                     "report_type", "patent_no", "applicants", "inventors",
                     "ipc_class", "standard_no", "standard_type", "industry",
                     "event_type", "source", "entities_name", "importance",
                     "language", "quality_score"):
            if args.get(key):
                filters[key] = args[key]

        if filters:
            payload["filters"] = filters
        return payload

    def _run_search_raw(self, args: dict) -> tuple[list[dict], list[str], int, float, str]:
        """Execute ONE search call and return STRUCTURED data.

        Returns (papers, formatted_lines, total, elapsed, retrieval_mode):
          - papers: list of {doc_id,title,authors,year,source,abstract,score}.
            abstract is FULL (frontend display needs it; the model-facing
            formatted_lines keep the 80-char trim).
          - formatted_lines: model-facing lines to be joined (NOT truncated here).
          - total, elapsed, retrieval_mode: metadata.

        Raises requests.Timeout / ValueError / Exception on failure — the caller
        decides how to surface the error.
        """
        query = args.get("query", "")
        if not query:
            raise ValueError("query is required")

        collection = args.get("collection", self.config.default_collection)
        top_k = min(args.get("top_k", self.config.default_top_k), 100)
        # If the request pinned a retrieval_mode, force it (overrides the LLM/auto choice).
        retrieval_mode = self.config.default_retrieval_mode or args.get("retrieval_mode") or "hybrid"
        # Rerank is configurable (default OFF): ~7s/query, model AUDIT filters relevance.
        # keyword/BM25 never reranks (no vector signal).
        enable_rerank = self.config.enable_rerank and retrieval_mode != "keyword"

        payload = self._build_payload(args, query, collection, top_k, retrieval_mode, enable_rerank)
        url = self.config.base_url.rstrip("/") + SEARCH_PATH
        headers = {"Content-Type": "application/json", "apikey": self.config.api_key}

        t0 = time.time()
        resp = requests.post(url, headers=headers, json=payload, timeout=self.config.timeout)
        resp.raise_for_status()
        body = resp.json()
        elapsed = time.time() - t0

        data = body.get("data")
        if data is None:
            raise RuntimeError(f"API error: {body.get('msg', 'Unknown error')}")

        results = data.get("results") or []
        total = data.get("total", 0)

        papers: list[dict] = []
        formatted: list[str] = [
            f"Found {total} results ({len(results)} returned, {elapsed:.2f}s, mode={retrieval_mode}):\n"
        ]
        # Drop title-less candidates up front: an empty title carries no signal
        # for the relevance filter and only pollutes the recommendation list.
        # (We also skip near-zero-content titles like "N/A", "(无标题)", whitespace.)
        _JUNK_TITLE = re.compile(r"^\s*(n/?a|无标题|none|null|未命名|\(无标题\))\s*$", re.I)
        seen_i = 0
        for item in results:
            meta = item.get("metadata") or {}
            score = float(item.get("score", 0) or 0)
            doc_id = str(item.get("doc_id", "") or "")
            title = (meta.get("title") or "").strip()
            if not title or len(title) < 3 or _JUNK_TITLE.match(title):
                continue  # skip title-less / junk-title candidates
            authors = list(meta.get("authors") or [])
            year = meta.get("year")
            source = (meta.get("journal") or meta.get("conference_name")
                      or meta.get("source") or collection)
            abstract = meta.get("abstract") or ""

            seen_i += 1  # 1-based numbering AFTER dropping junk, so filter indices line up
            papers.append({
                "doc_id": doc_id,
                "title": title,
                "authors": authors,
                "year": year,
                "source": source,
                "abstract": abstract,  # FULL — frontend truncates on display
                "score": score,
            })

            # Model-facing lines: trimmed abstract (kept compact for the 7B)
            formatted.append(f"[{seen_i}] score={score:.4f}")
            formatted.append(f"  doc_id: {doc_id or 'N/A'}")
            formatted.append(f"  title: {title}")
            if abstract:
                abs_text = abstract[:80]
                formatted.append(f"  abstract: {abs_text}{'...' if len(abstract) > 80 else ''}")
            if authors:
                formatted.append(f"  authors: {', '.join(authors[:3])}")
            if year:
                formatted.append(f"  year: {year}")
            formatted.append("")

        return papers, formatted, total, elapsed, retrieval_mode

    @staticmethod
    def _join_truncated(lines: list[str], max_chars: int) -> str:
        output = "\n".join(lines)
        if len(output) > max_chars:
            output = output[:max_chars] + "\n...(truncated)"
        return output

    # ── search_papers ────────────────────────────────────────────────────

    def _exec_search(self, args: dict) -> dict[str, Any]:
        """Single-query search. Returns the model-facing formatted string AND a
        structured `papers` list (full metadata, keyed by doc_id upstream).
        """
        try:
            papers, formatted, total, elapsed, mode = self._run_search_raw(args)
        except requests.Timeout:
            return {"output": "API timeout.", "returncode": 1, "exception_info": "Timeout", "papers": []}
        except ValueError as e:
            return {"output": f"Error: {e}", "returncode": 1, "exception_info": "", "papers": []}
        except Exception as e:
            return {"output": f"API error: {e}", "returncode": 1, "exception_info": str(e), "papers": []}

        output = self._join_truncated(formatted, self.config.max_result_chars)
        return {
            "output": output, "returncode": 0, "exception_info": "", "papers": papers,
            "search_meta": {"total": total, "elapsed": elapsed, "mode": mode},
        }

    # ── search_batch (parallel multi-query) ─────────────────────────────

    def _exec_search_batch(self, args: dict) -> dict[str, Any]:
        """Run multiple queries in parallel, dedupe + merge by score.

        Returns the model-facing formatted string AND a structured `papers`
        list (merged, full metadata). Failed individual queries are skipped.
        """
        from concurrent.futures import ThreadPoolExecutor

        queries = args.get("queries") or []
        # queries may arrive as a list of strings or list of {query:...} dicts
        norm_queries = []
        for q in queries:
            if isinstance(q, str):
                norm_queries.append(q)
            elif isinstance(q, dict) and q.get("query"):
                norm_queries.append(q["query"])
        queries = [q for q in norm_queries if q and q.strip()][:2]  # cap at 2

        if not queries:
            return {"output": "Error: queries list is empty.", "returncode": 1, "exception_info": "", "papers": []}

        collection = args.get("collection", self.config.default_collection)
        top_k = min(args.get("top_k", self.config.default_top_k), 100)

        # Shared filters for all queries
        shared = {"collection": collection, "top_k": top_k}
        if args.get("retrieval_mode"):
            shared["retrieval_mode"] = args["retrieval_mode"]
        if args.get("year_range"):
            shared["year_range"] = args["year_range"]
        if args.get("keywords"):
            shared["keywords"] = args["keywords"]

        def run_one(q: str):
            single = {"query": q, **shared}
            try:
                papers, _fmt, _total, _elapsed, _mode = self._run_search_raw(single)
                # Auto-relax: if 0 results and we had restrictive filters, retry relaxed.
                # The API's keywords filter is strict AND-matching and often nukes results;
                # keyword (BM25) mode is also far better for Chinese than hybrid.
                if not papers and (shared.get("year_range") or shared.get("retrieval_mode") not in (None, "keyword")):
                    # Retry in keyword (BM25) mode — best for Chinese — but KEEP
                    # keywords. Dropping keywords to chase hits is what pulled in
                    # off-topic results on a frequent term (e.g. '智能体' recalling
                    # cognition/petrochemical/fishway papers for a civil-engineering
                    # topic). An empty batch surfaced to the filter is strictly
                    # better than polluted recall.
                    relaxed = {k: v for k, v in single.items() if k != "year_range"}
                    relaxed["retrieval_mode"] = "keyword"
                    try:
                        papers, _f2, _t2, _e2, _m2 = self._run_search_raw(relaxed)
                        if papers:
                            logger.info("search_batch auto-relaxed %r: %d papers (kept keywords, dropped year, mode=keyword)", q, len(papers))
                    except Exception:
                        pass
                return q, papers
            except Exception as e:
                logger.warning("search_batch query failed: %r -> %s", q, e)
                return q, None

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=min(len(queries), 5)) as pool:
            outcomes = list(pool.map(run_one, queries))
        elapsed = time.time() - t0

        # Collect + dedupe + merge structured papers by doc_id
        seen: dict[str, dict] = {}  # doc_id -> merged entry
        for q, papers in outcomes:
            if not papers:
                continue
            for p in papers:
                did = p.get("doc_id")
                if not did:
                    continue
                if did in seen:
                    seen[did]["matched_queries"].add(q)
                    seen[did]["score"] = max(seen[did]["score"], p["score"])
                else:
                    p["matched_queries"] = {q}
                    seen[did] = p

        # Sort by score desc; tie-break by number of matched queries
        merged = sorted(
            seen.values(),
            key=lambda x: (x["score"], len(x.get("matched_queries", []))),
            reverse=True,
        )[:top_k * 2]  # keep a bit more

        # Format output (model-facing, trimmed abstracts)
        lines = [
            f"Parallel search: {len(queries)} queries in {elapsed:.2f}s → "
            f"{len(seen)} unique papers (after dedupe), top {len(merged)} shown.\n"
        ]
        for i, item in enumerate(merged, 1):
            lines.append(f"[{i}] score={item['score']:.4f} (matched {len(item.get('matched_queries', []))} queries)")
            lines.append(f"  doc_id: {item.get('doc_id', 'N/A')}")
            if item.get("title"):
                lines.append(f"  title: {item['title']}")
            ab = item.get("abstract") or ""
            if ab:
                lines.append(f"  abstract: {ab[:80]}{'...' if len(ab) > 80 else ''}")
            if item.get("authors"):
                lines.append(f"  authors: {', '.join(item['authors'][:3])}")
            if item.get("year"):
                lines.append(f"  year: {item['year']}")
            lines.append("")

        output = self._join_truncated(lines, self.config.max_result_chars)
        return {
            "output": output, "returncode": 0, "exception_info": "",
            "papers": merged,  # FULL structured list (full abstracts)
            "search_meta": {"total": len(seen), "elapsed": elapsed,
                            "mode": shared.get("retrieval_mode", "hybrid")},
        }

    # ── fetch_paper ──────────────────────────────────────────────────────

    def _exec_fetch(self, args: dict) -> dict[str, Any]:
        collection = args.get("collection", "")
        doc_id = args.get("doc_id", "")
        max_length = min(args.get("max_length", 2000), 3000)

        if not collection or not doc_id:
            return {"output": "Error: collection and doc_id required.", "returncode": 1, "exception_info": ""}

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
                return {"output": "No full text available.", "returncode": 0, "exception_info": ""}

            truncated = len(full_text) > max_length
            text = full_text[:max_length] if truncated else full_text

            header = f"Full text of {doc_id} ({collection}, {len(full_text)} chars, {elapsed:.2f}s)"
            if truncated:
                header += f" — showing first {max_length} chars"

            return {"output": header + ":\n\n" + text, "returncode": 0, "exception_info": ""}

        except Exception as e:
            return {"output": f"API error: {e}", "returncode": 1, "exception_info": str(e)}

    # ── Environment interface ────────────────────────────────────────────

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return {"paper_search_base_url": self.config.base_url}

    def serialize(self) -> dict:
        return {"info": {"config": {"environment": self.config.model_dump(mode="json")}}}
