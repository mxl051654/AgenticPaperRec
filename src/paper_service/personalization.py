"""Personalization field schema, defaults, and UI metadata.

Single source of truth for the personalized-paper-recommendation fields
(see 个性化论文推荐.pdf). Used by:
  - schemas.py  → Pydantic validation + defaults
  - server.py   → LLM auto-summarize prompts + profile injection into the agent
  - index.html  → dynamic config form rendering

Two groups:
  USER_PROFILE        — long-term user preferences (research interests, ...)
  PERSONALIZATION_CFG — retrieval/re-ranking knobs (weights, toggles, ...)
"""

from __future__ import annotations

# ── Default values (mirror the PDF defaults) ─────────────────────────────────

DEFAULT_USER_PROFILE: dict = {
    "research_interests": [],
    "preferred_topics": [],
    "preferred_methods": [],
    "preferred_domains": [],
    "preferred_venues": [],
    "preferred_collection": "journal",
    "preferred_year_range": {"from": None, "to": None},
    "negative_preferences": [],
    "language": "zh",
    "recommend_style": "standard",
}

DEFAULT_PERSONALIZATION_CONFIG: dict = {
    "use_dialogue_history": True,
    "use_user_profile": True,
    "query_rewrite": True,
    "preference_weight": 0.5,
    "relevance_weight": 0.5,
    "diversity_weight": 0.0,
    "freshness_weight": 0.0,
    "retrieval_mode": None,        # None=auto; keyword(BM25)/semantic(vector)/hybrid
    "enable_rerank": False,        # rerank after recall (slower, ~7s/query)
    "deduplicate_by_doc_id": True,
    "max_chunks_per_doc": 3,
    "generate_recommend_reason": True,
    "reason_granularity": "standard",
}

# ── Field metadata for rendering + editing ───────────────────────────────────
# Each entry: key -> {label, type, help, options?(for enum), min/max?(for number)}
# type ∈ {tags, text, enum, number, bool, year_range}

USER_PROFILE_FIELDS: list[dict] = [
    {"key": "research_interests", "label": "研究兴趣", "type": "tags",
     "help": "用户长期研究兴趣，如 [\"大模型\", \"RAG\", \"个性化推荐\"]"},
    {"key": "preferred_topics", "label": "偏好细分主题", "type": "tags",
     "help": "用户偏好的细分研究主题"},
    {"key": "preferred_methods", "label": "偏好技术方法", "type": "tags",
     "help": "如 [\"检索增强生成\", \"重排序\", \"表示学习\"]"},
    {"key": "preferred_domains", "label": "偏好应用领域", "type": "tags",
     "help": "如 [\"人工智能\", \"信息检索\"]"},
    {"key": "preferred_venues", "label": "偏好会议/期刊", "type": "tags",
     "help": "如 [\"SIGIR\", \"KDD\", \"ACL\", \"WWW\"]"},
    {"key": "preferred_collection", "label": "偏好文献类型", "type": "enum",
     "options": [("journal", "期刊"), ("conference", "会议"), ("thesis", "学位论文"),
                 ("report", "科技报告"), ("patent", "专利"), ("standard", "标准"),
                 ("techupdates", "科技动态")],
     "help": "优先检索的文献类型（检索时优先使用该 collection）"},
    {"key": "preferred_year_range", "label": "偏好年份范围", "type": "year_range",
     "help": "用户偏好的发表年份区间"},
    {"key": "negative_preferences", "label": "负向偏好（排除）", "type": "tags",
     "help": "用户不感兴趣或希望排除的主题/方法/领域"},
    {"key": "language", "label": "偏好语言", "type": "enum",
     "options": [("zh", "中文"), ("en", "英文"), ("both", "中英都行")],
     "help": "用户偏好的论文/输出语言"},
    {"key": "recommend_style", "label": "推荐理由风格", "type": "enum",
     "options": [("brief", "简洁"), ("standard", "标准"), ("detailed", "详细")],
     "help": "推荐理由的详略程度"},
]

PERSONALIZATION_CONFIG_FIELDS: list[dict] = [
    {"key": "use_dialogue_history", "label": "使用对话历史", "type": "bool",
     "help": "是否使用用户对话历史进行检索意图增强"},
    {"key": "use_user_profile", "label": "使用用户画像", "type": "bool",
     "help": "是否使用用户偏好 profile"},
    {"key": "query_rewrite", "label": "查询改写", "type": "bool",
     "help": "是否基于对话历史与偏好改写检索查询"},
    {"key": "preference_weight", "label": "偏好权重", "type": "number",
     "min": 0.0, "max": 1.0, "step": 0.05,
     "help": "个性化偏好在最终排序中的权重"},
    {"key": "relevance_weight", "label": "相关性权重", "type": "number",
     "min": 0.0, "max": 1.0, "step": 0.05,
     "help": "原始检索相关性在最终排序中的权重"},
    {"key": "diversity_weight", "label": "多样性权重", "type": "number",
     "min": 0.0, "max": 1.0, "step": 0.05,
     "help": "结果多样性权重"},
    {"key": "freshness_weight", "label": "时效性权重", "type": "number",
     "min": 0.0, "max": 1.0, "step": 0.05,
     "help": "文献时效性权重"},
    {"key": "retrieval_mode", "label": "检索模式", "type": "enum",
     "options": [("", "自动"), ("keyword", "关键词 (BM25)"),
                 ("semantic", "语义向量"), ("hybrid", "混合")],
     "help": "召回的检索模式；留空=按查询语言自动选择（中文倾向 BM25）"},
    {"key": "enable_rerank", "label": "召回重排序 (rerank)", "type": "bool",
     "help": "召回后是否启用 rerank 重排（更准但 +~7s/查询，部分中文查询不稳定）"},
    {"key": "deduplicate_by_doc_id", "label": "按 doc_id 去重聚合", "type": "bool",
     "help": "是否按 doc_id 对命中片段做论文级去重与聚合"},
    {"key": "max_chunks_per_doc", "label": "每篇论文最大片段数", "type": "number",
     "min": 1, "max": 10, "step": 1, "help": "每篇论文最多保留的命中片段数量"},
    {"key": "generate_recommend_reason", "label": "生成推荐理由", "type": "bool",
     "help": "是否生成个性化推荐理由"},
    {"key": "reason_granularity", "label": "推荐理由粒度", "type": "enum",
     "options": [("brief", "简洁"), ("standard", "标准"), ("detailed", "详细")],
     "help": "推荐理由粒度"},
]

# Quick lookup of allowed enum values (for validation)
_ENUM_VALUES: dict[str, set] = {
    f["key"]: {v for v, _ in f["options"]}
    for f in USER_PROFILE_FIELDS + PERSONALIZATION_CONFIG_FIELDS
    if f["type"] == "enum"
}


def coerce_profile(data: dict | None) -> dict:
    """Merge user-provided profile onto defaults; drop unknown keys, coerce enums,
    and normalize any list field given as a single comma-separated string
    (handles '大模型，RAG，推荐' typed into one tag → ['大模型','RAG','推荐'])."""
    import re
    out = {k: _copy(v) for k, v in DEFAULT_USER_PROFILE.items()}
    if not data:
        return out
    for k, v in data.items():
        if k not in out:
            continue  # reject undefined fields (PDF WARNING: 400 on unknown)
        if k in _ENUM_VALUES and v not in _ENUM_VALUES[k]:
            continue
        if isinstance(out[k], list) and isinstance(v, str):
            v = [s.strip() for s in re.split(r"[,，、]", v) if s.strip()]
        out[k] = v
    return out


def coerce_config(data: dict | None) -> dict:
    """Merge user-provided config onto defaults; coerce enums/clamp numbers."""
    out = {k: v for k, v in DEFAULT_PERSONALIZATION_CONFIG.items()}
    if not data:
        return out
    field_by_key = {f["key"]: f for f in PERSONALIZATION_CONFIG_FIELDS}
    for k, v in data.items():
        if k not in out:
            continue
        f = field_by_key.get(k)
        if not f:
            continue
        if f["type"] == "enum" and v not in _ENUM_VALUES[k]:
            continue
        if f["type"] == "number":
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            v = max(f["min"], min(f["max"], v))
        out[k] = v
    return out


def _copy(v):
    import copy
    return copy.deepcopy(v)


# ── Prompt snippet: render a profile into compact text for the agent ─────────

def profile_to_prompt_snippet(profile: dict) -> str:
    """Turn a user_profile dict into a compact instruction block for the agent."""
    lines = []
    p = profile or {}
    if p.get("research_interests"):
        lines.append(f"- 长期研究兴趣: {', '.join(p['research_interests'])}")
    if p.get("preferred_topics"):
        lines.append(f"- 偏好主题: {', '.join(p['preferred_topics'])}")
    if p.get("preferred_methods"):
        lines.append(f"- 偏好方法: {', '.join(p['preferred_methods'])}")
    if p.get("preferred_domains"):
        lines.append(f"- 偏好领域: {', '.join(p['preferred_domains'])}")
    if p.get("preferred_venues"):
        lines.append(f"- 偏好会议/期刊: {', '.join(p['preferred_venues'])}")
    yr = p.get("preferred_year_range") or {}
    if yr.get("from") or yr.get("to"):
        lines.append(f"- 偏好年份范围: {yr.get('from','?')}~{yr.get('to','?')}")
    if p.get("negative_preferences"):
        lines.append(f"- 负向偏好(应尽量避免): {', '.join(p['negative_preferences'])}")
    if p.get("language"):
        lang = {"zh": "中文", "en": "英文", "both": "中英文均可"}.get(p["language"], p["language"])
        lines.append(f"- 偏好语言: {lang}")
    if p.get("recommend_style"):
        style = {"brief": "简洁", "standard": "标准", "detailed": "详细"}.get(
            p["recommend_style"], p["recommend_style"])
        lines.append(f"- 推荐理由风格: {style}")
    if not lines:
        return ""
    return "用户个性化画像 (PERSONALIZATION):\n" + "\n".join(lines)


def config_to_prompt_snippet(cfg: dict) -> str:
    """Turn personalization_config knobs into ranking-guidance text for the agent."""
    c = cfg or {}
    parts = []
    pw = c.get("preference_weight", 0.5)
    rw = c.get("relevance_weight", 0.5)
    if c.get("use_user_profile", True) and pw > 0:
        parts.append(
            f"排序时个性化偏好权重={pw}、检索相关性权重={rw}：当偏好权重较高时，"
            f"优先保留与用户画像契合的论文；相关性权重较高时更贴近查询本身。"
        )
    if c.get("diversity_weight", 0) > 0:
        parts.append(f"结果多样性权重={c['diversity_weight']}：在相关度接近时，"
                     f"尽量覆盖不同子方向/方法，避免主题过度集中。")
    if c.get("freshness_weight", 0) > 0:
        parts.append(f"时效性权重={c['freshness_weight']}：同等条件下优先推荐更近年的论文。")
    gran = {"brief": "每条推荐理由不超过1句", "standard": "每条推荐理由1-2句",
            "detailed": "每条推荐理由2-3句，体现与用户画像的匹配点"}.get(
        c.get("reason_granularity", "standard"), "")
    if gran and c.get("generate_recommend_reason", True):
        parts.append(gran)
    if not parts:
        return ""
    return "个性化排序/解释策略 (PERSONALIZATION CONFIG):\n" + "\n".join(parts)
