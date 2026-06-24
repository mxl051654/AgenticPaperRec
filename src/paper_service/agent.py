"""Streaming paper recommendation agent — orchestrated pipeline.

Replaces the free-form ReAct loop with a deterministic multi-round pipeline:

    for round in 1..max_rounds:
        1. QUERY-GEN turn  (tools ON, only search_batch):
              model streams its strategy, then emits ONE search_batch call.
              We execute it and collect STRUCTURED papers (doc_id → metadata).
        2. FILTER turn     (tools SUPPRESSED):
              model sees (user topic + THIS round's new titles) and returns
              strict JSON {relevant:[indices/titles], evaluation:{good,sufficient,reason}}.
              We resolve selected entries by index → doc_id → full metadata.
        3. yield a `filtered_papers` SSE event → frontend appends (deduped by doc_id).
        4. if evaluation.sufficient (or round==max_rounds): stop.

There is NO final re-rank / consolidation step — the per-round filtered papers
ARE the output, streamed incrementally (per the product decision).

Design constraints (verified against miniagent source):
  - The environment cannot call the LLM; only the agent can. So the "filter tool"
    is an orchestrated model call inside the agent, not an env-registered tool.
  - The filter/query-gen turns NEVER go through DefaultAgent.step() /
    _get_next_user_message() (zero actions → NoActionsDone exit). run_stream
    drives everything directly via model.query_stream.
  - New config fields live on a PaperAgentConfig subclass (pydantic would
    otherwise silently drop unknown kwargs).
"""

import json
import re
import time
import uuid
from collections.abc import Generator
from typing import Any

from miniagent.agents.default import AgentConfig, DefaultAgent


class PaperAgentConfig(AgentConfig):
    """AgentConfig + the orchestrated pipeline's knobs (max_rounds etc.).

    Subclassed so these YAML keys are captured instead of being silently
    dropped by pydantic when DefaultAgent does ``AgentConfig(**kwargs)``.
    """

    max_rounds: int = 6
    filter_template: str = ""
    query_gen_max_tokens: int = 512
    filter_max_tokens: int = 512


class StreamingPaperAgent(DefaultAgent):
    """Paper recommendation agent that yields streaming SSE events via an
    orchestrated 检索→过滤 loop. See module docstring."""

    def __init__(self, model, env, *, user_agent=None, **kwargs):
        # Force our config subclass so max_rounds / filter_template / *_max_tokens
        # are captured from YAML.
        super().__init__(model, env, user_agent=user_agent,
                         config_class=PaperAgentConfig, **kwargs)

    # ── main loop ──────────────────────────────────────────────────────────

    def run_stream(self, task: str = "", **kwargs) -> Generator[dict, None, dict]:
        """Orchestrated retrieve→filter pipeline.

        Yields SSE-compatible event dicts:
          {"type": "session_start", "session_id": "..."}
          {"type": "status", "phase": "query_gen"|"filter", "round": N, "content": "..."}
          {"type": "thinking", "content": "..."}                 -- LLM text delta
          {"type": "tool_executing", "tool": "search_batch", "args": {...}}
          {"type": "tool_result", "tool": "search_batch", "output": "...", "returncode": 0}
          {"type": "filtered_papers", "round": N, "papers": [...], "evaluation": {...}}
          {"type": "done", "submission": "", "exit_status": "..."}
          {"type": "error", "message": "..."}
        """
        session_id = str(uuid.uuid4())[:8]
        self.extra_template_vars |= {"task": task, **kwargs}
        self.messages: list[dict] = []
        self.n_search_calls = 0
        self.n_calls = 0
        self.cost = 0.0
        self._papers_by_doc: dict[str, dict] = {}   # cumulative doc_id → full metadata
        self._used_doc_ids: set[str] = set()        # already emitted (for cumulative count)
        self.trajectory: list[dict] = []            # per-round reasoning chain (persisted)

        yield {"type": "session_start", "session_id": session_id}

        # System + first user message (reuse parent helpers)
        self.add_messages(self.model.format_message(
            role="system", content=self._render_template(self.config.system_template)))
        self.add_messages(self.model.format_message(
            role="user", content=self._render_template(self.config.instance_template)))

        max_rounds = self.config.max_rounds
        last_eval: dict | None = None
        no_new_streak = 0

        for round_n in range(1, max_rounds + 1):
            # ── 1. QUERY-GEN turn ──
            yield {"type": "status", "phase": "query_gen", "round": round_n,
                   "content": f"🔍 第 {round_n} 轮检索中…"}
            batch_result = yield from self._run_query_gen_turn(round_n, last_eval)

            if not batch_result or batch_result.get("returncode") != 0:
                yield {"type": "status", "phase": "query_gen", "round": round_n,
                       "content": "⚠️ 本轮检索失败，结束。"}
                break

            # ── 2. accumulate NEW papers (dedupe against cumulative) ──
            new_papers = batch_result.get("papers", []) or []
            round_new: list[dict] = []
            for p in new_papers:
                did = p.get("doc_id")
                if not did:
                    continue
                clean = {k: v for k, v in p.items() if k != "matched_queries"}
                if did not in self._papers_by_doc:
                    self._papers_by_doc[did] = clean
                    round_new.append(clean)
                elif p.get("score", 0) > self._papers_by_doc[did].get("score", 0):
                    # already seen: keep the higher score
                    self._papers_by_doc[did]["score"] = p["score"]

            if not round_new:
                no_new_streak += 1
                if no_new_streak >= 2:
                    yield {"type": "status", "phase": "filter", "round": round_n,
                           "content": "✅ 连续两轮无新候选（召回已饱和），结束检索。"}
                    break
                yield {"type": "status", "phase": "filter", "round": round_n,
                       "content": "⏭️ 本轮无新候选，需换全新角度再搜…"}
                last_eval = {"good": False, "sufficient": False,
                             "reason": f"第{round_n}轮无新候选，需换全新角度",
                             "_kept_n": 0, "_kept_titles": ""}
                continue
            no_new_streak = 0

            # ── 3. FILTER turn ──
            yield {"type": "status", "phase": "filter", "round": round_n,
                   "content": f"🧹 第 {round_n} 轮过滤中…（{len(round_new)} 篇新候选）"}
            filt = yield from self._run_filter_turn(round_n, round_new)

            # ── 4. emit filtered papers ──
            kept = filt["kept_papers"]
            for p in kept:
                if p.get("doc_id"):
                    self._used_doc_ids.add(p["doc_id"])
            yield {"type": "filtered_papers", "round": round_n,
                   "papers": kept, "evaluation": filt["evaluation"]}

            # ── 4b. record this round in the reasoning trajectory ──
            kept_ids = {p.get("doc_id") for p in kept}
            dropped = [
                {"doc_id": p.get("doc_id"), "title": (p.get("title") or "")[:60],
                 "score": p.get("score", 0)}
                for p in round_new if p.get("doc_id") not in kept_ids
            ]
            self.trajectory.append({
                "round": round_n,
                "search": batch_result.get("search_args", {}),
                "n_candidates": len(round_new),
                "kept": [{"doc_id": p.get("doc_id"), "title": (p.get("title") or "")[:60],
                          "score": p.get("score", 0)} for p in kept],
                "dropped_count": len(dropped),
                "dropped_sample": dropped[:8],
                "evaluation": filt["evaluation"],
            })

            # ── 5. decide: continue or stop ──
            last_eval = {
                **filt["evaluation"],
                "_kept_n": len(kept),
                "_kept_titles": "、".join((p.get("title") or "")[:30] for p in kept[:6]),
            }
            if filt["evaluation"].get("sufficient"):
                yield {"type": "status", "phase": "filter", "round": round_n,
                       "content": f"✅ 评估为充分，结束检索（累计 {len(self._used_doc_ids)} 篇）。"}
                break

        # Closing — NO paper list (papers already streamed incrementally).
        yield {"type": "done", "submission": "", "exit_status": "OrchestrationComplete"}
        return self.serialize()

    # ── per-turn helpers ───────────────────────────────────────────────────

    def _run_query_gen_turn(self, round_n: int, last_eval: dict | None, *,
                            retry: bool = False) -> Generator[dict, None, dict]:
        """One query-gen turn: stream reasoning, emit ONE search_batch call,
        execute it. Returns the env.execute() result dict (contains 'papers').
        """
        query_messages = self._build_query_gen_messages(round_n, last_eval, retry)
        final_message = yield from self._stream_model_turn(
            query_messages, max_tokens=self.config.query_gen_max_tokens, suppress_tools=False)
        if final_message is None:
            return {"returncode": 1, "output": "no model response", "papers": []}

        self.add_messages(final_message)
        actions = final_message.get("extra", {}).get("actions", [])
        sb = next((a for a in actions if a.get("tool") == "search_batch"), None)

        if sb is None and not retry:
            # The model didn't call search_batch — nudge once and retry.
            # (parse_toolcall_actions returns [] — not an error — for no tool calls,
            #  so we detect it explicitly rather than relying on FormatError.)
            self.add_messages({"role": "user",
                "content": "你刚才没有调用 search_batch。请立即、且只调用一次 search_batch 工具完成本轮检索。"})
            return (yield from self._run_query_gen_turn(round_n, last_eval, retry=True))
        if sb is None:
            yield {"type": "status", "phase": "query_gen", "round": round_n,
                   "content": "⚠️ 模型未发起检索，结束。"}
            return {"returncode": 1, "output": "no search_batch call", "papers": []}

        args = sb.get("args", {})
        yield {"type": "tool_executing", "tool": "search_batch", "args": args}
        output = self.env.execute(sb)
        self.n_search_calls += 1

        display = (output.get("output") or "")[:2000]
        yield {"type": "tool_result", "tool": "search_batch", "args": args,
               "output": display, "returncode": output.get("returncode", 0)}

        # Append the (model-facing, trimmed) observation to history.
        self.add_messages(*self.model.format_observation_messages(
            final_message, [output], self.get_template_vars()))
        output["search_args"] = args  # for trajectory recording
        return output

    def _run_filter_turn(self, round_n: int, round_new: list[dict]
                         ) -> Generator[dict, None, dict]:
        """One filter turn (tools suppressed): judge titles → JSON → resolve
        metadata. Filter messages are NOT added to self.messages (kept as a
        side computation; the next query-gen turn gets a compact feedback note
        instead). Returns {'kept_papers': [...], 'evaluation': {...}}.
        """
        messages = self._build_filter_messages(round_n, round_new)
        final_message = yield from self._stream_model_turn(
            messages, max_tokens=self.config.filter_max_tokens, suppress_tools=True)
        content = (final_message or {}).get("content") or ""

        parsed = self._parse_filter_json(content)
        if parsed is None:
            # Retry once with a stricter nudge.
            nudge = messages + [{"role": "user",
                "content": ("你刚才的输出不是合法 JSON。请【只】输出形如 "
                            '{"relevant":[...],"evaluation":{...}} 的一行 JSON，不要任何其它内容。')}]
            final_message = yield from self._stream_model_turn(
                nudge, max_tokens=self.config.filter_max_tokens, suppress_tools=True)
            content = (final_message or {}).get("content") or ""
            parsed = self._parse_filter_json(content) or {
                "relevant": [],
                "evaluation": {"good": False, "sufficient": False,
                               "reason": "filter JSON 解析失败"},
            }

        kept = self._resolve_papers(parsed.get("relevant", []), round_new)
        # NO fallback. If the filter kept nothing, it means the whole batch was
        # off-topic and the filter judged correctly — emit an empty list and let
        # the main loop move to the next round. The previous "keep top-scored by
        # retrieval score" fallback is what surfaced garbage: when an entire
        # collection has nothing on the topic (e.g. the report lib for a civil-
        # engineering query), its highest-scoring hits are still junk (food /
        # Wigner crystal / cardiology reports). Trust the filter; never pad.
        if not kept:
            parsed = parsed or {"evaluation": {}}
            ev = parsed.get("evaluation", {}) or {}
            ev.setdefault("reason", "本轮候选与主题均不相关，已全部丢弃")
            parsed["evaluation"] = ev
        return {"kept_papers": kept, "evaluation": parsed.get("evaluation", {})}

    def _stream_model_turn(self, messages: list[dict], *, max_tokens: int,
                           suppress_tools: bool) -> Generator[dict, None, dict | None]:
        """Drain model.query_stream: forward text deltas as 'thinking' events,
        return the final message dict. Times each turn and logs it.
        """
        self.n_calls += 1
        _t0 = time.time()
        gen = self.model.query_stream(
            messages, _suppress_tools=suppress_tools, max_tokens=max_tokens)
        final_message: dict | None = None
        while True:
            try:
                event = next(gen)
                if event.get("type") == "text_delta":
                    yield {"type": "thinking", "content": event["content"]}
            except StopIteration as e:
                final_message = e.value
                break
        self.cost += (final_message or {}).get("extra", {}).get("cost", 0.0)
        _n_act = len((final_message or {}).get("extra", {}).get("actions", []))
        self.logger.info("model_turn | call=%d elapsed=%.2fs actions=%d suppress=%s",
                         self.n_calls, time.time() - _t0, _n_act, suppress_tools)
        return final_message

    # ── message / prompt builders ──────────────────────────────────────────

    def _build_query_gen_messages(self, round_n: int, last_eval: dict | None,
                                  retry: bool) -> list[dict]:
        msgs = self.messages
        if hasattr(self.env, "prepare_model_messages"):
            msgs = self.env.prepare_model_messages(msgs, self.get_template_vars())
        msgs = self._compress_history(msgs)
        extra: list[dict] = []
        # NOTE: feedback/nudge use 'user' not 'system'. Some OpenAI-compatible
        # endpoints (sticloud / Qwen3.5) reject a system message anywhere but the
        # very first position; appended mid-conversation as a user note still
        # reads as an instruction.
        if retry:
            extra.append({"role": "user",
                "content": "上一轮未正确调用 search_batch。本轮必须且只能调用一次 search_batch。"})
        if round_n > 1 and last_eval:
            suff = last_eval.get("sufficient")
            extra.append({"role": "user", "content": (
                f"【第{round_n - 1}轮反馈】过滤后保留 {last_eval.get('_kept_n', 0)} 篇相关："
                f"{last_eval.get('_kept_titles', '')}。评价：{last_eval.get('reason', '')}。"
                + ("已较充分，可继续补充其它角度。" if suff
                   else "仍不足，请换全新的术语组合/检索角度/collection 再搜一次。"))})
        return msgs + extra

    def _build_numbered_titles(self, papers: list[dict]) -> str:
        # Include a short abstract snippet. Title alone is too thin for a 7B to
        # judge domain relevance: it keys on the most salient token (e.g. '智能体')
        # and ignores whether the paper's domain actually matches the topic. The
        # abstract disambiguates "智能体+交通/石化/鱼道" from real civil-engineering
        # applications.
        lines = []
        for i, p in enumerate(papers, 1):
            title = p.get('title') or '（无标题）'
            year = p.get('year') or '?'
            abstract = (p.get('abstract') or '').strip()
            snip = ""
            if abstract:
                snip = " | 摘要: " + (abstract[:90] + "…" if len(abstract) > 90 else abstract)
            lines.append(f"{i}. {title} ({year}){snip}")
        return "\n".join(lines)

    def _build_filter_messages(self, round_n: int, round_new: list[dict]) -> list[dict]:
        """Fresh, focused context for the filter (NOT the full history).

        The filter needs only the user's TOPIC — not the full task string (which
        carries recall/TARGET/diversity directives that are noise for relevance
        judging). Fall back to task only when no standalone query was supplied.
        """
        sys_text = self._render_template(self.config.filter_template)
        topic = (self.extra_template_vars.get("user_query")
                 or self.extra_template_vars.get("task", ""))
        numbered = self._build_numbered_titles(round_new)
        cumulative = len(self._used_doc_ids)
        user = (
            f"用户主题：{topic}\n\n"
            f"已累计保留的相关论文：{cumulative} 篇。\n"
            f"本轮候选论文（标题+年份+摘要，共 {len(round_new)} 篇）：\n{numbered}\n\n"
            f"请按规则只输出一行 JSON。"
        )
        return [{"role": "system", "content": sys_text}, {"role": "user", "content": user}]

    # ── filter output parsing & resolution ─────────────────────────────────

    def _resolve_papers(self, relevant: list, round_new: list[dict]) -> list[dict]:
        """Map the model's indices/titles → doc_id → full metadata from the
        cumulative dict. Tolerates 0/1-based indices and title substrings.
        """
        by_idx = {i: p for i, p in enumerate(round_new, 1)}
        out: list[dict] = []
        seen_did: set[str] = set()
        for r in relevant or []:
            did = None
            if isinstance(r, bool):
                continue  # avoid bool being treated as int 1/0
            if isinstance(r, int):
                p = by_idx.get(r) or by_idx.get(r - 1)
                did = p.get("doc_id") if p else None
            elif isinstance(r, str):
                rs = r.strip()
                if rs.isdigit():
                    n = int(rs)
                    p = by_idx.get(n) or by_idx.get(n - 1)
                    did = p.get("doc_id") if p else None
                elif rs:
                    # Strip trailing year suffixes the model often appends,
                    # e.g. "Title (2023)" or "Title - 2023" → "Title".
                    rs_clean = re.sub(r"\s*[\(（]\s*\d{4}\s*[\)）].*$", "", rs).strip()
                    rs_clean = re.sub(r"\s*[-–]\s*\d{4}\s*$", "", rs_clean).strip()
                    rsl = rs_clean.lower()
                    rsl_full = rs.lower()
                    for p in round_new:
                        pt = (p.get("title") or "").lower()
                        # bidirectional substring: either contains the other
                        if (rsl and (rsl in pt or pt in rsl)) or (rsl_full and (rsl_full in pt or pt in rsl_full)):
                            did = p.get("doc_id")
                            break
            if did and did in self._papers_by_doc and did not in seen_did:
                seen_did.add(did)
                out.append(self._papers_by_doc[did])
        return out

    @staticmethod
    def _parse_filter_json(text: str) -> dict | None:
        """Robustly parse the filter's JSON output from a streaming 7B."""
        if not text:
            return None
        s = text.strip()
        # strip code fences / leading prose
        s = re.sub(r"^```(?:json)?\s*", "", s).rstrip("`").strip()

        try:
            return StreamingPaperAgent._coerce_filter_obj(json.loads(s))
        except Exception:
            pass
        # extract the first {...} block
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                return StreamingPaperAgent._coerce_filter_obj(json.loads(m.group(0)))
            except Exception:
                pass
        return None

    @staticmethod
    def _coerce_filter_obj(o: Any) -> dict | None:
        if not isinstance(o, dict):
            return None
        ev = o.get("evaluation")
        if isinstance(ev, str):
            ev = {"reason": ev}
        if not isinstance(ev, dict):
            ev = {}
        ev.setdefault("good", False)
        ev.setdefault("sufficient", False)
        ev.setdefault("reason", "")
        rel = o.get("relevant")
        if rel is None:
            rel = o.get("relevant_indices") or o.get("keep") or o.get("papers") or []
        if isinstance(rel, (int, str)):
            rel = [rel]
        return {"relevant": list(rel or []), "evaluation": ev}

    # ── history compression (kept from the previous version) ───────────────

    @staticmethod
    def _compress_history(messages: list[dict]) -> list[dict]:
        """Keep only the LAST 2 tool-result messages full; compress older ones
        to short title digests. Bounds query-gen context across many rounds
        without losing recency. Only large tool-result messages (role=="tool")
        are shortened; all other messages are kept verbatim.
        """
        if not messages:
            return messages
        tool_idx = [
            i for i, m in enumerate(messages)
            if m.get("role") == "tool" and len(str(m.get("content", ""))) > 300
        ]
        if len(tool_idx) <= 2:
            return messages
        keep_full = set(tool_idx[-2:])
        compressed = []
        for i, m in enumerate(messages):
            if i in tool_idx and i not in keep_full:
                content = str(m.get("content", ""))
                titles = []
                for line in content.splitlines():
                    if line.strip().startswith("title:"):
                        titles.append(line.split("title:", 1)[1].strip()[:50])
                digest = "Earlier results (titles): " + " | ".join(titles[:6])
                digest += f"\n...({len(titles)} papers from prior recall rounds, kept for dedup)"
                m = {**m, "content": digest}
            compressed.append(m)
        return compressed
