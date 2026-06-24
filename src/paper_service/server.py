"""FastAPI web service for paper recommendation with SSE streaming."""

# The dev box exports a SOCKS proxy (all_proxy=socks5://...) that httpx cannot
# use without the optional `socksio` package. Our LLM (vLLM) is on localhost and
# the search gateway matches *.cn in no_proxy, so we never need a proxy here.
# Drop the SOCKS vars BEFORE litellm/httpx build any client.
import os as _os
for _k in ("all_proxy", "ALL_PROXY"):
    _os.environ.pop(_k, None)

import asyncio
import json
import logging
import queue
import threading
import uuid
from pathlib import Path

import yaml
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from miniagent.agents.default import DefaultAgent
from miniagent.models.litellm_model import LitellmModel

from paper_service import auth, storage
from paper_service.agent import StreamingPaperAgent
from paper_service.llm_utils import summarize_title, summarize_user_profile
from paper_service.model import StreamingLitellmModel
from paper_service.personalization import (
    DEFAULT_PERSONALIZATION_CONFIG,
    DEFAULT_USER_PROFILE,
    PERSONALIZATION_CONFIG_FIELDS,
    USER_PROFILE_FIELDS,
    config_to_prompt_snippet,
    profile_to_prompt_snippet,
)
from paper_service.schemas import (
    AuthResponse,
    HealthResponse,
    LoginRequest,
    OkResponse,
    PersonalizationDetailResponse,
    ProfileResponse,
    ProfileUpdateRequest,
    RecommendRequest,
    RecommendResponse,
    RegisterRequest,
    RenameResponse,
    SessionCreateRequest,
    SessionDetail,
    SessionOut,
    SessionRenameRequest,
    SummarizeProfileResponse,
    UserOut,
)

logger = logging.getLogger("paper_service")
# Ensure INFO logs from paper_service.* reach the (redirected) stderr → log file,
# since uvicorn only configures its own loggers by default.
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(logging.INFO)
# miniagent's DefaultAgent logs under the "agent" name; without a handler it
# stays at WARNING and its INFO timing logs (model_turn) never show. Share the
# same handler so per-turn latency is observable.
_ag = logging.getLogger("agent")
if logger.handlers and not _ag.handlers:
    _ag.addHandler(logger.handlers[0])
_ag.setLevel(logging.INFO)

# ── Config ──────────────────────────────────────────────────────────────────

CONFIG_DIR = Path(__file__).parent
CONFIG = yaml.safe_load((CONFIG_DIR / "config.yaml").read_text(encoding="utf-8"))

# ── Environment overrides ───────────────────────────────────────────────────
# Allow deploying against EXTERNAL LLM / search endpoints without editing
# config.yaml. Env wins over the YAML defaults. Set these in the environment
# (or a sourced .env) before launch. See .env.example.
_mkwargs = CONFIG.setdefault("model", {}).setdefault("model_kwargs", {})
if _os.environ.get("PAPER_LLM_API_BASE"):
    _mkwargs["api_base"] = _os.environ["PAPER_LLM_API_BASE"]
if _os.environ.get("PAPER_LLM_API_KEY"):
    _mkwargs["api_key"] = _os.environ["PAPER_LLM_API_KEY"]
if _os.environ.get("PAPER_LLM_MODEL"):
    CONFIG["model"]["model_name"] = _os.environ["PAPER_LLM_MODEL"]
_envcfg = CONFIG.setdefault("environment", {})
if _os.environ.get("PAPER_SEARCH_BASE_URL"):
    _envcfg["base_url"] = _os.environ["PAPER_SEARCH_BASE_URL"]
if _os.environ.get("PAPER_SEARCH_API_KEY"):
    _envcfg["api_key"] = _os.environ["PAPER_SEARCH_API_KEY"]
# Where the service listens (defaults inside run.py; mirror here for docs).
PAPER_HOST = _os.environ.get("PAPER_SERVICE_HOST", "0.0.0.0")
PAPER_PORT = int(_os.environ.get("PAPER_SERVICE_PORT", "8001"))

# ── FastAPI App ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="Paper Recommendation Service",
    version="0.2.0",
    description="Academic paper recommendation service with accounts, history & personalization",
)


@app.on_event("startup")
def _startup() -> None:
    """Ensure the SQLite DB and tables exist."""
    storage.init_db()


# ── Unified error format ────────────────────────────────────────────────────
# Frontend readableError() keys off `data.detail`; we keep that field but make
# Pydantic 422 errors readable as a single Chinese string (instead of the raw
# [{loc,msg,type}] array), while preserving `errors` for programmatic use.

@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request, exc: RequestValidationError):
    msg = "; ".join(
        f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()
    )
    return JSONResponse(
        status_code=422,
        content={"detail": f"参数校验失败：{msg}", "errors": exc.errors()},
    )


def _own_session(session_id: str, user: dict = Depends(auth.require_user)) -> dict:
    """Resolve a session that belongs to the current user, or 404.

    Centralizes the ownership check that session endpoints重复 inline.
    """
    session = storage.get_session(user["id"], session_id)
    if not session:
        raise HTTPException(404, "会话不存在或不属于当前用户")
    return session


def _optional_user(authorization: str | None = Header(default=None)) -> dict | None:
    """Resolve the bearer token to a user if present; otherwise None.

    Auth is OPTIONAL on the recommend endpoint so the unauthenticated test pages
    and the legacy flow keep working. Authenticated callers get personalization.
    """
    token = None
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer" and value:
            token = value.strip()
    return storage.get_user_by_token(token) if token else None


def _profile_interests(profile: dict) -> list[str]:
    """Flatten the standing-interest term lists (de-duped, capped) — the recall
    basis for empty-query 'recommend by profile' mode.

    Each stored value is also split on Chinese/English/ideograph commas, so a user
    who typed '大模型，RAG，推荐' into a single tag still yields three interests.
    """
    import re
    out: list[str] = []
    for k in ("research_interests", "preferred_topics", "preferred_methods", "preferred_domains"):
        for v in (profile.get(k) or []):
            for part in re.split(r"[,，、]", str(v)):
                part = part.strip()
                if part and part not in out:
                    out.append(part)
    return out[:12]


def _extract_titles(content: str) -> str:
    """Extract paper titles from a stored assistant message for multi-turn
    context compression. Tolerates the new '已推荐论文：\\n- Title | authors | year'
    digest and older '|'-delimited lists. Returns a 、-joined string.
    """
    import re
    titles: list[str] = []
    for line in (content or "").splitlines():
        ls = line.strip().lstrip("-").strip()
        if not ls or ls.endswith("：") or ls.startswith("已推荐"):
            continue
        seg = ls.split("|")[0].strip()
        seg = re.sub(r"^\d+[.、)]\s*", "", seg).strip()  # drop "1." / "1、" / "1)"
        if len(seg) > 2 and seg not in titles:
            titles.append(seg[:40])
    return "、".join(titles[:6])


def _papers_digest(papers: list[dict]) -> str:
    """Compact one-line-per-paper digest of streamed papers, for DB persistence
    (so conversation history shows what was recommended and later turns can
    summarize it). The new flow streams papers via `filtered_papers` events and
    leaves `done.submission` empty — we synthesize this digest for storage.
    """
    lines = []
    for p in papers:
        title = (p.get("title") or "").strip()
        authors = ", ".join((p.get("authors") or [])[:3])
        year = p.get("year") or "?"
        lines.append(f"- {title} | {authors} | {year}")
    return ("已推荐论文：\n" + "\n".join(lines)) if lines else ""


def _build_task(request: RecommendRequest, personalization: dict | None = None) -> str:
    """Build the task string from the request, including user preferences.

    `personalization` (optional) carries the user_profile snippet, the
    personalization_config snippet, and recent dialogue_history — woven in so
    the agent's RECALL/AUDIT/RANK reflects the user's long-term interests.
    """
    # ── Personalization data ────────────────────────────────────────────────
    p = personalization or {}
    cfg = p.get("config", {})
    profile = p.get("profile", {})
    history = p.get("dialogue_history", []) or []
    query = (request.query or "").strip()

    parts: list[str] = []
    if query:
        parts.append(query)
    else:
        # Empty query → recommend by the user's profile. The ONE case where standing
        # interests legitimately drive RECALL (they ARE the topic, not pollution).
        interests = _profile_interests(profile)
        if not interests:
            raise HTTPException(
                400, "查询为空：请先在「个性化配置」中设置研究兴趣等偏好，再使用按偏好推荐")
        parts.append(
            "用户未输入具体查询，希望按其长期研究兴趣推荐最相关、最新的论文。\n"
            f"研究方向(围绕这些做召回/排序): {'、'.join(interests)}")

    parts.append(
        f"[TARGET: recommend up to {request.top_n} STRICTLY relevant papers. Each round you tune "
        f"and run ONE search_batch for high-recall candidates; the system filters them by relevance "
        f"(title-level) and tells you the result + whether it's sufficient. If not sufficient, "
        f"search again with a genuinely different strategy (up to 6 rounds). NEVER pad with "
        f"placeholders — every recommended paper must be a real one the system found.]"
    )

    # Profile injection — RECALL-SAFE: only fields that TIGHTEN results are put in the prompt
    # (exclusions / year / venues / language / style). Standing interest / method / topic / domain
    # term-lists are intentionally NOT dumped here — a 7B model copies visible terms into recall
    # queries, which pollutes retrieval and breaks strict relevance (per PDF, the profile biases
    # RERANK, not RECALL). Those fields stay on the stored profile and feed summarize_user_profile.
    prof_lines: list[str] = []
    if cfg.get("use_user_profile", True):
        yr = profile.get("preferred_year_range") or {}
        if yr.get("from") or yr.get("to"):
            prof_lines.append(f"偏好年份 {yr.get('from','?')}~{yr.get('to','?')}（作为年份过滤/排序参考）")
        if profile.get("preferred_venues"):
            prof_lines.append("偏好来源: " + ", ".join(profile["preferred_venues"])
                              + "（相关度相当时优先）")
        coll_map = {"journal": "期刊", "conference": "会议", "thesis": "学位论文",
                    "report": "科技报告", "patent": "专利", "standard": "标准",
                    "techupdates": "科技动态"}
        if profile.get("preferred_collection"):
            pc = profile["preferred_collection"]
            prof_lines.append("偏好文献类型: " + coll_map.get(pc, pc)
                              + f"（【全程锁定】 collection={pc} 检索，不得轮换到其他文献类型；"
                              f"可在该类型内换子主题/方法/任务视角）")
        if profile.get("negative_preferences"):
            prof_lines.append("排除方向: " + ", ".join(profile["negative_preferences"])
                              + "（AUDIT 时丢弃这类论文——这是排除项，绝不可当作检索词去搜）")
        lang_map = {"zh": "中文", "en": "英文", "both": "中英均可"}
        if profile.get("language"):
            prof_lines.append("偏好语言: " + lang_map.get(profile["language"], profile["language"]))
        style_map = {"brief": "简洁", "standard": "标准", "detailed": "详细"}
        if profile.get("recommend_style"):
            prof_lines.append("推荐理由风格: " + style_map.get(profile["recommend_style"], profile["recommend_style"]))
    if prof_lines:
        parts.append("个性化（仅用于 AUDIT 排序/筛选，禁止写入检索 queries 或 keywords）:\n  - "
                     + "\n  - ".join(prof_lines))

    cfg_snip = config_to_prompt_snippet(cfg)
    if cfg_snip:
        parts.append(cfg_snip)

    if cfg.get("use_dialogue_history", True) and history:
        # Multi-turn: keep prior USER turns verbatim, but compress prior
        # ASSISTANT recommendations to a title digest — no full model answers
        # in context, so it doesn't bloat across turns.
        hist_lines = []
        for h in history[-8:]:
            if not h.get("content"):
                continue
            if h.get("role") == "user":
                hist_lines.append(f"  - 用户: {h['content'][:200]}")
            else:
                titles = _extract_titles(h["content"])
                hist_lines.append(f"  - 上轮已推荐: {titles or h['content'][:80]}")
        hist_txt = "\n".join(hist_lines)
        if hist_txt.strip():
            intent_note = "近期对话上下文（用于理解当前真实意图）:\n" + hist_txt
            if cfg.get("query_rewrite", True):
                intent_note += ("\n(query_rewrite 已启用：可据此把【当前主题】改写得更规范，"
                                 "补充同义词/英文术语/规范表述；但不得偏移主题、不得拼接无关偏好词。)")
            parts.append(intent_note)
    elif cfg.get("query_rewrite", True):
        parts.append("query_rewrite 已启用：可用同义词/英文术语/规范表述扩展【当前查询主题】，但不得偏移主题。")

    # ── Anti-repetition: each recall batch must differ ─────────────────────
    parts.append(
        "检索多样性（强制）：每个 search_batch 的 queries 必须用【全新的术语组合或检索角度】，"
        "严禁与之前任何一轮的查询重复；换 collection 不算新查询。若某角度已搜过，下一轮必须换"
        "同义词、换语言(中/英)、换方法/任务/数据集视角，或换更细分的子主题。"
    )

    if request.collection and request.collection != "journal":
        parts.append(f"Preferred collection: {request.collection}")
    if request.year_filter:
        parts.append(f"Year filter: {request.year_filter}")
    elif profile.get("preferred_year_range") and (
        profile["preferred_year_range"].get("from")
        or profile["preferred_year_range"].get("to")
    ):
        yr = profile["preferred_year_range"]
        parts.append(f"Preferred year range: {yr.get('from')}-{yr.get('to')}")
    if request.top_k != 5:
        parts.append(f"Results per search: {request.top_k}")
    return "\n".join(parts)


def _apply_retrieval_prefs(env_config: dict, persona: dict, request: RecommendRequest) -> None:
    """检索三配置：用户偏好优先，请求参数作向后兼容 fallback。

    v2 起 retrieval_mode / enable_rerank / 文献类型由用户偏好接口统一管理；
    RecommendRequest 同名字段保留仅为兼容旧前端，不再推荐使用。
    """
    prof = persona.get("profile") or {}
    cfg = persona.get("config") or {}
    env_config["default_collection"] = (
        prof.get("preferred_collection") or request.collection or "journal")
    rm = cfg.get("retrieval_mode") or request.retrieval_mode
    if rm:
        env_config["default_retrieval_mode"] = rm
    if cfg.get("enable_rerank") is not None:
        env_config["enable_rerank"] = cfg["enable_rerank"]
    elif request.enable_rerank is not None:
        env_config["enable_rerank"] = request.enable_rerank


# ── Endpoints ───────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse)
async def health():
    return {
        "status": "healthy",
        "version": "0.2.0",
        "model": CONFIG.get("model", {}).get("model_name", "unknown"),
        "features": ["accounts", "history", "personalization"],
    }


@app.post("/api/v1/recommend", response_model=RecommendResponse)
async def recommend(request: RecommendRequest, user: dict | None = Depends(_optional_user)):
    """Paper recommendation endpoint.

    Auth is optional: unauthenticated calls behave as before; authenticated calls
    (with `session_id`) inject the user's profile/config/dialogue_history and
    persist the turn into the conversation history.

    Returns SSE stream if request.stream is True (default),
    otherwise returns a JSON response.
    """
    persona = _prepare_personalization(user, request)
    if request.stream:
        return StreamingResponse(
            _stream_recommendation(request, persona),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        return await _non_streaming_recommendation(request, persona)


def _prepare_personalization(user: dict | None, request: RecommendRequest) -> dict:
    """Load profile/config for an authenticated request; if a session is given,
    also seed dialogue_history and persist the turn + auto-title.

    Personalization (profile/config) applies whenever the user is authenticated —
    a selected session only ADDS history + persistence. This way an empty-query
    'recommend by profile' works even before the user picks a session.
    Returns {} only for unauthenticated requests (legacy anonymous behavior).
    """
    if not user:
        return {}

    profile, config = storage.get_profile(user["id"])

    # Authenticated but no session selected: apply personalization, skip persistence.
    if not request.session_id:
        return {"profile": profile, "config": config, "dialogue_history": [],
                "user_id": user["id"]}

    session = storage.get_session(user["id"], request.session_id)
    if not session:
        raise HTTPException(404, f"会话 {request.session_id} 不存在或不属于当前用户")

    history = storage.gather_dialogue_history(user["id"], request.session_id, limit=8)

    # Persist the user query BEFORE running so subsequent turns see it.
    # Empty query → store a readable 'by profile' placeholder (the recall basis is
    # built from the profile in _build_task).
    query = (request.query or "").strip()
    if query:
        user_msg = query
        meta = {"collection": request.collection, "top_n": request.top_n}
    else:
        interests = _profile_interests(profile)
        user_msg = "（按我的偏好推荐" + (
            f"：{'、'.join(interests)}）" if interests else "）")
        meta = {"collection": request.collection, "top_n": request.top_n,
                "by_profile": True}
    storage.add_message(request.session_id, "user", user_msg, meta=meta)

    # Auto-title the session on its first user turn
    if session.get("title") in (None, "", "新会话") and (session.get("msg_count", 0) == 0):
        if query:
            title = summarize_title(query)
        else:
            interests = _profile_interests(profile)
            title = ("偏好推荐·" + interests[0]) if interests else "偏好推荐"
        storage.rename_session(user["id"], request.session_id, title)
        session["title"] = title

    return {"profile": profile, "config": config, "dialogue_history": history,
            "user_id": user["id"], "session_id": request.session_id}


# ── Streaming implementation ────────────────────────────────────────────────


async def _stream_recommendation(request: RecommendRequest, persona: dict):
    """Generate SSE events from the streaming agent via a thread + queue bridge."""
    model_config = {**CONFIG.get("model", {})}
    env_config = {**CONFIG.get("environment", {})}
    agent_config = {**CONFIG.get("agent", {})}

    if request.model_name:
        model_config["model_name"] = request.model_name
    # Retrieval prefs (mode / rerank / collection) come from the user's
    # personalization config; request fields are a backward-compatible fallback.
    _apply_retrieval_prefs(env_config, persona, request)

    event_queue: queue.Queue = queue.Queue()
    submission_holder: dict = {}
    trajectory_holder: dict = {}

    def agent_thread():
        """Run the streaming agent in a background thread."""
        import time as _time
        _t0 = _time.time()
        try:
            from paper_service.environment import PaperSearchEnvironment

            env = PaperSearchEnvironment(**env_config)
            model = StreamingLitellmModel(**model_config)
            agent = StreamingPaperAgent(model, env, **agent_config)

            task = _build_task(request, persona)

            streamed_papers: list[dict] = []
            for event in agent.run_stream(task, user_query=(request.query or "").strip()):
                et = event.get("type")
                if et == "filtered_papers":
                    streamed_papers.extend(event.get("papers", []))
                elif et == "done":
                    submission_holder["submission"] = event.get("submission", "")
                event_queue.put(event)

            # The new pipeline streams papers via `filtered_papers` events and
            # done.submission is empty — synthesize a digest for persistence so
            # history shows what was recommended.
            if streamed_papers:
                submission_holder["submission"] = _papers_digest(streamed_papers)

            # Capture the full reasoning chain (per-round queries, kept/dropped papers,
            # filter evaluations) so it can be persisted for debugging/transparency.
            trajectory_holder["trajectory"] = getattr(agent, "trajectory", [])

            logger.info("recommend_done | total=%.2fs n_search=%d n_model=%d papers=%d sub_len=%d",
                        _time.time() - _t0, getattr(agent, "n_search_calls", -1),
                        agent.n_calls, len(streamed_papers),
                        len(submission_holder.get("submission", "")))
            event_queue.put(None)  # Signal completion
        except Exception as e:
            logger.error(f"Agent thread error: {e}", exc_info=True)
            event_queue.put({"type": "error", "message": str(e)})
            event_queue.put(None)

    thread = threading.Thread(target=agent_thread, daemon=True)
    thread.start()

    try:
        while True:
            try:
                event = event_queue.get(timeout=0.1)
            except queue.Empty:
                await asyncio.sleep(0.05)
                continue

            if event is None:
                break

            sse_data = json.dumps(event, ensure_ascii=False)
            yield f"data: {sse_data}\n\n"
    finally:
        thread.join(timeout=5)

    # Persist the assistant turn (personalized, session-scoped only)
    _persist_assistant(persona, submission_holder.get("submission", ""),
                       trajectory=trajectory_holder.get("trajectory"))

    yield "data: [DONE]\n\n"


# ── Non-streaming implementation ───────────────────────────────────────────


async def _non_streaming_recommendation(request: RecommendRequest, persona: dict):
    """Non-streaming recommendation: runs agent synchronously, returns JSON."""
    model_config = {**CONFIG.get("model", {})}
    env_config = {**CONFIG.get("environment", {})}
    agent_config = {**CONFIG.get("agent", {})}

    if request.model_name:
        model_config["model_name"] = request.model_name
    # Retrieval prefs (mode / rerank / collection) come from the user's
    # personalization config; request fields are a backward-compatible fallback.
    _apply_retrieval_prefs(env_config, persona, request)

    from paper_service.environment import PaperSearchEnvironment

    env = PaperSearchEnvironment(**env_config)
    model = LitellmModel(**model_config)
    agent = DefaultAgent(model, env, **agent_config)

    task = _build_task(request, persona)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, lambda: agent.run(task))
    submission = result.get("submission", "")

    _persist_assistant(persona, submission)

    return RecommendResponse(
        status="success",
        answer=submission,
        session_id=persona.get("session_id") or str(uuid.uuid4())[:8],
    )


def _persist_assistant(persona: dict, submission: str, *, trajectory: list | None = None) -> None:
    """Save the assistant's recommendation as a message in the session (if any).

    The full reasoning chain (per-round search args, kept/dropped papers, filter
    evaluations) is stored in meta.trajectory for debugging and transparency.
    """
    if not persona or not submission or not persona.get("session_id"):
        return
    try:
        meta = {"personalized": True}
        if trajectory:
            meta["trajectory"] = trajectory
        storage.add_message(
            persona["session_id"], "assistant", submission, meta=meta,
        )
    except Exception as e:  # never let persistence break the response
        logger.warning("failed to persist assistant message: %s", e)


# ── Accounts ────────────────────────────────────────────────────────────────


@app.post("/api/v1/auth/register", response_model=AuthResponse)
async def register(req: RegisterRequest):
    """Register a new user account."""
    return auth.register(req.username, req.password)


@app.post("/api/v1/auth/login", response_model=AuthResponse)
async def login(req: LoginRequest):
    """Log in and receive a bearer token."""
    return auth.login(req.username, req.password)


@app.get("/api/v1/auth/me", response_model=UserOut)
async def me(user: dict = Depends(auth.require_user)):
    """Return the currently authenticated user."""
    return {"id": user["id"], "username": user["username"],
            "created_at": user["created_at"]}


# ── Conversation sessions & history ─────────────────────────────────────────


@app.get("/api/v1/sessions", response_model=list[SessionOut])
async def list_sessions(user: dict = Depends(auth.require_user)):
    """List the current user's conversation sessions (newest first)."""
    return storage.list_sessions(user["id"])


@app.post("/api/v1/sessions", response_model=SessionOut)
async def create_session(req: SessionCreateRequest, user: dict = Depends(auth.require_user)):
    """Create a new conversation session."""
    return storage.create_session(user["id"], req.title or "新会话")


@app.get("/api/v1/sessions/{session_id}", response_model=SessionDetail)
async def get_session(session: dict = Depends(_own_session)):
    """Get a session with its full message history (for 'load & continue')."""
    return {
        "id": session["id"],
        "title": session["title"],
        "created_at": session["created_at"],
        "updated_at": session["updated_at"],
        "messages": storage.list_messages(session["id"]),
    }


@app.patch("/api/v1/sessions/{session_id}", response_model=RenameResponse)
async def rename_session(req: SessionRenameRequest, session: dict = Depends(_own_session)):
    """Rename (or re-summarize) a session title."""
    title = req.title.strip()
    storage.rename_session(session["user_id"], session["id"], title)
    return {"ok": True, "title": title}


@app.delete("/api/v1/sessions/{session_id}", response_model=OkResponse)
async def delete_session(session: dict = Depends(_own_session)):
    """Delete a session and all its messages."""
    storage.delete_session(session["user_id"], session["id"])
    return {"ok": True}


@app.post("/api/v1/sessions/{session_id}/summarize-title", response_model=RenameResponse)
async def summarize_session_title(session: dict = Depends(_own_session)):
    """Re-generate a session title from its first user message via the LLM."""
    msgs = storage.list_messages(session["id"])
    first_user = next((m["content"] for m in msgs if m["role"] == "user"), session["title"])
    title = summarize_title(first_user)
    storage.rename_session(session["user_id"], session["id"], title)
    return {"ok": True, "title": title}


# ── Personalization: user_profile + personalization_config ──────────────────


@app.get("/api/v1/users/me/personalization", response_model=PersonalizationDetailResponse)
async def get_personalization(user: dict = Depends(auth.require_user)):
    """Return the user's profile + config, plus the field schema for the UI."""
    profile, config = storage.get_profile(user["id"])
    return {
        "profile": profile,
        "config": config,
        "defaults": {
            "profile": DEFAULT_USER_PROFILE,
            "config": DEFAULT_PERSONALIZATION_CONFIG,
        },
        "fields": {
            "profile": USER_PROFILE_FIELDS,
            "config": PERSONALIZATION_CONFIG_FIELDS,
        },
    }


@app.put("/api/v1/users/me/personalization", response_model=ProfileResponse)
async def update_personalization(req: ProfileUpdateRequest,
                                 user: dict = Depends(auth.require_user)):
    """Update (partial) the user's profile and/or config. Coerced server-side."""
    profile = req.profile.model_dump(exclude_none=True) if req.profile else None
    config = req.config.model_dump(exclude_none=True) if req.config else None
    storage.save_profile(user["id"], profile, config)
    profile, config = storage.get_profile(user["id"])
    return ProfileResponse(profile=profile, config=config)


@app.post("/api/v1/users/me/personalization/summarize", response_model=SummarizeProfileResponse)
async def summarize_personalization(apply: bool = True,
                                    user: dict = Depends(auth.require_user)):
    """LLM auto-summarizes a user_profile from the user's conversation history.

    Gathers recent user turns across ALL sessions, asks the model to extract a
    profile, and (unless apply=false) saves it as the new default config.
    """
    dialogue = _gather_all_dialogue(user["id"], limit=20)
    suggested = summarize_user_profile(dialogue)
    if apply:
        storage.save_profile(user["id"], suggested, None)
    return {"ok": True, "applied": apply, "profile": suggested,
            "turns_seen": len(dialogue)}


def _gather_all_dialogue(user_id: int, limit: int = 20) -> list[dict]:
    """Recent user turns across all of a user's sessions, for profile mining."""
    sessions = storage.list_sessions(user_id)
    turns: list[dict] = []
    for s in sessions:
        for m in storage.list_messages(s["id"]):
            if m["role"] == "user" and m["content"]:
                turns.append({"role": "user", "content": m["content"][:400]})
        if len(turns) >= limit:
            break
    return turns[:limit]


# ── API Proxy (for test pages, avoids CORS) ────────────────────────────────

import httpx

# Shared httpx client for proxying to the search API
_http_client: httpx.AsyncClient | None = None


@app.post("/api/v1/searchKnowledgeChunks")
async def proxy_search(request: dict):
    """Proxy search API calls to avoid CORS issues in the test page."""
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(timeout=60, trust_env=False)
    env_config = CONFIG.get("environment", {})
    base_url = env_config.get("base_url", "http://hyret.sticloud.cn")
    api_key = env_config.get("api_key", "")
    url = base_url.rstrip("/") + "/api/v1/searchKnowledgeChunks"
    resp = await _http_client.post(url, json=request, headers={
        "Content-Type": "application/json",
        "apikey": api_key,
    })
    return JSONResponse(content=resp.json(), status_code=resp.status_code)


@app.post("/api/paper/fetchPaperInfo")
async def proxy_fetch(request: dict):
    """Proxy fetch API calls to avoid CORS issues in the test page."""
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(timeout=120, trust_env=False)
    env_config = CONFIG.get("environment", {})
    base_url = env_config.get("base_url", "http://hyret.sticloud.cn")
    api_key = env_config.get("api_key", "")
    url = base_url.rstrip("/") + "/api/paper/fetchPaperInfo"
    resp = await _http_client.post(url, json=request, headers={
        "Content-Type": "application/json",
        "apikey": api_key,
    })
    return JSONResponse(content=resp.json(), status_code=resp.status_code)


# ── Test webpage ────────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the test webpage."""
    html_path = Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
