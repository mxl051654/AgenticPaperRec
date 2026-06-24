"""Pydantic models for the paper recommendation API."""

from typing import Optional

from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    """Incoming recommendation request."""

    query: str = Field(
        default="",
        description="研究查询或主题；留空则按用户偏好(user_profile)推荐最相关论文",
        max_length=2000,
    )
    collection: str = Field(
        "journal",
        description="Default collection to search: journal, conference, thesis, report, patent, standard, techupdates",
    )
    retrieval_mode: Optional[str] = Field(
        None,
        description="检索模式: keyword (BM25/关键词), semantic (语义向量), hybrid (混合). 留空则由系统按查询语言自动选择",
    )
    enable_rerank: Optional[bool] = Field(
        False,
        description="是否启用 rerank 重排序（较慢，约+7s/查询，且对部分中文查询不稳定）",
    )
    top_k: int = Field(
        5,
        description="Default number of results per search",
        ge=1,
        le=100,
    )
    top_n: int = Field(
        10,
        description="Number of papers to include in the final ranked recommendation list",
        ge=1,
        le=30,
    )
    year_filter: Optional[list[int]] = Field(
        None,
        description="Filter by publication year, e.g. [2023, 2024]",
    )
    model_name: Optional[str] = Field(
        None,
        description="Override the default LLM model",
    )
    stream: bool = Field(
        True,
        description="Enable SSE streaming (default: true)",
    )
    session_id: Optional[str] = Field(
        None,
        description="会话 ID。登录后传入可把本次推荐计入历史会话并注入个性化画像/历史",
    )


class RecommendResponse(BaseModel):
    """Non-streaming response (when stream=false)."""

    status: str
    answer: str
    session_id: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    model: str


# ── Auth ──────────────────────────────────────────────────────────────────────


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32, description="用户名")
    password: str = Field(..., min_length=6, max_length=128, description="密码")


class LoginRequest(BaseModel):
    username: str
    password: str


class AuthResponse(BaseModel):
    id: int
    username: str
    token: str


# ── Sessions & messages ───────────────────────────────────────────────────────


class SessionCreateRequest(BaseModel):
    title: Optional[str] = Field(None, description="可选的会话标题，留空则由 LLM 生成")


class SessionRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    meta: Optional[dict] = None
    created_at: str


# ── Personalization: user_profile + personalization_config ───────────────────
# Mirrors 个性化论文推荐.pdf. Fields are validated/coerced in storage via
# personalization.coerce_profile / coerce_config.


class UserProfile(BaseModel):
    research_interests: Optional[list[str]] = None
    preferred_topics: Optional[list[str]] = None
    preferred_methods: Optional[list[str]] = None
    preferred_domains: Optional[list[str]] = None
    preferred_venues: Optional[list[str]] = None
    preferred_collection: Optional[str] = None
    preferred_year_range: Optional[dict] = None
    negative_preferences: Optional[list[str]] = None
    language: Optional[str] = None
    recommend_style: Optional[str] = None


class PersonalizationConfig(BaseModel):
    use_dialogue_history: Optional[bool] = None
    use_user_profile: Optional[bool] = None
    query_rewrite: Optional[bool] = None
    preference_weight: Optional[float] = None
    relevance_weight: Optional[float] = None
    diversity_weight: Optional[float] = None
    freshness_weight: Optional[float] = None
    retrieval_mode: Optional[str] = None      # ""(auto)|keyword|semantic|hybrid
    enable_rerank: Optional[bool] = None
    deduplicate_by_doc_id: Optional[bool] = None
    max_chunks_per_doc: Optional[int] = None
    generate_recommend_reason: Optional[bool] = None
    reason_granularity: Optional[str] = None


class ProfileUpdateRequest(BaseModel):
    """Partial update — None fields keep existing value."""

    profile: Optional[UserProfile] = None
    config: Optional[PersonalizationConfig] = None


class ProfileResponse(BaseModel):
    profile: dict
    config: dict


# ── Normalized response models (so every endpoint has an OpenAPI contract) ───


class UserOut(BaseModel):
    """Current user (no secrets). `GET /api/v1/auth/me`."""

    id: int
    username: str
    created_at: str


class SessionOut(BaseModel):
    """Session summary (list item / create result)."""

    id: str
    title: str
    created_at: str
    updated_at: str
    msg_count: int = 0


class SessionDetail(SessionOut):
    """Session + full message history. `GET /api/v1/sessions/{id}`.

    response_model filters out get_session's SELECT * internals (e.g. user_id).
    """

    messages: list[MessageOut] = []


class OkResponse(BaseModel):
    """Generic ok ack. `DELETE /api/v1/sessions/{id}`."""

    ok: bool = True


class RenameResponse(BaseModel):
    """`PATCH /api/v1/sessions/{id}`, `summarize-title`."""

    ok: bool = True
    title: str


class PersonalizationDetailResponse(BaseModel):
    """`GET /api/v1/users/me/personalization` — profile+config + form schema meta."""

    profile: dict
    config: dict
    defaults: dict
    fields: dict


class SummarizeProfileResponse(BaseModel):
    """`POST /api/v1/users/me/personalization/summarize`."""

    ok: bool
    applied: bool
    profile: dict
    turns_seen: int
