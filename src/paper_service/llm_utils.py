"""Lightweight LLM calls (litellm) for: conversation title summary and
auto-summarized user profile / personalization config from dialogue history.

Reuses the model config from config.yaml (vLLM-served Qwen2.5-7B-Instruct).
These are simple, non-streaming completions — kept separate from the agent.
"""

from __future__ import annotations

# Drop the SOCKS proxy before litellm/httpx build a client (see server.py note).
import os as _os
for _k in ("all_proxy", "ALL_PROXY"):
    _os.environ.pop(_k, None)

import json
import logging
import re

import litellm

logger = logging.getLogger("paper_service.llm_utils")


def _model_cfg() -> dict:
    """Lazily read model name + kwargs from config.yaml."""
    from .server import CONFIG
    m = CONFIG.get("model", {})
    return {
        "model": m.get("model_name", "openai/Qwen2.5-7B-Instruct"),
        "model_kwargs": {k: v for k, v in m.get("model_kwargs", {}).items()
                         if k in ("api_base", "api_key", "drop_params")},
    }


def _complete(system: str, user: str, *, max_tokens: int = 300,
              temperature: float = 0.3) -> str:
    cfg = _model_cfg()
    resp = litellm.completion(
        model=cfg["model"],
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        stream=False,
        temperature=temperature,
        max_tokens=max_tokens,
        **cfg["model_kwargs"],
    )
    return (resp.choices[0].message.content or "").strip()


# ── Conversation title ───────────────────────────────────────────────────────

def summarize_title(first_user_msg: str) -> str:
    """Generate a short (<=16 char) Chinese title for a conversation."""
    if not first_user_msg:
        return "新会话"
    system = (
        "你是会话标题生成器。根据用户的第一句话，生成一个简短的中文标题，"
        "概括其研究主题。要求：纯文本、不加引号/标点、不超过16个汉字、"
        "只输出标题本身，不要任何解释。"
    )
    try:
        out = _complete(system, first_user_msg[:500], max_tokens=40, temperature=0.2)
        # strip quotes/punctuation/leading labels, collapse whitespace
        out = out.strip().strip("\"'""''「」【】").split("\n")[0].strip()
        out = re.sub(r"^(标题[:：]|会话标题[:：])", "", out).strip()
        if not out:
            return "新会话"
        return out[:24]
    except Exception as e:
        logger.warning("summarize_title failed: %s", e)
        # Fallback: first ~16 chars of the message
        return first_user_msg[:16].replace("\n", " ").strip() or "新会话"


# ── Auto-summarized user profile + config ────────────────────────────────────

_PROFILE_SYSTEM = """你是一个用户画像抽取助手。根据用户的多轮对话历史，归纳出该用户的个性化论文推荐画像。
只输出一个 JSON 对象，必须严格包含以下字段（用中文填写数组内容，没有则填空数组 []）：
{
  "research_interests": [string],      // 长期研究兴趣
  "preferred_topics": [string],         // 偏好细分主题
  "preferred_methods": [string],        // 偏好技术方法
  "preferred_domains": [string],        // 偏好应用领域
  "preferred_venues": [string],         // 偏好会议/期刊(英文缩写)
  "preferred_year_range": {"from": int|null, "to": int|null},
  "negative_preferences": [string],     // 明确不感兴趣/排除的方向
  "language": "zh|en|both",
  "recommend_style": "brief|standard|detailed"
}
规则：1) 只输出 JSON，不要任何解释或 markdown 代码块；2) 字段值必须从对话中可推断，不要编造；3) language 默认 zh，recommend_style 默认 standard。"""


def summarize_user_profile(dialogue: list[dict]) -> dict:
    """Auto-summarize a user_profile dict from dialogue history.

    `dialogue` = [{"role": "user"|"assistant", "content": "..."}, ...].
    Returns a coerced profile dict (validated against allowed fields).
    """
    from .personalization import coerce_profile

    if not dialogue:
        return coerce_profile(None)

    transcript = "\n".join(
        f"{'用户' if d.get('role') == 'user' else '助手'}: {d.get('content', '')}"
        for d in dialogue if d.get("content")
    )[:4000]

    if not transcript.strip():
        return coerce_profile(None)

    try:
        raw = _complete(_PROFILE_SYSTEM, transcript, max_tokens=500, temperature=0.2)
        # extract JSON object (tolerate stray text / code fences)
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return coerce_profile(None)
        data = json.loads(m.group(0))
        return coerce_profile(data)
    except Exception as e:
        logger.warning("summarize_user_profile failed: %s", e)
        return coerce_profile(None)
