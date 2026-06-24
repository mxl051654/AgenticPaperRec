"""Turing Environment: append-only View DAG for instruction tracking.

Core invariant: every reachable conversation state equals exactly one View.
Each View snapshots its active instruction set (frozenset), so state reconstruction
is a simple dict lookup — no status machines, no cascade logic.

Three operations:
  OP-A RESOLVE_BASE(utterance) → base View (LLM)
  OP-B DELTA(base_view, utterance) → diff (LLM)
  OP-C COMMIT(base_view, delta) → new View (deterministic, optional LLM for artifact)

Two modes:
  - tool: agent calls resolve_base + emit_delta explicitly
  - default (auto): runs OP-A/B/C internally in prepare_model_messages()
"""

import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ── Tool schemas ──────────────────────────────────────────────────────────────

RESOLVE_BASE_TOOL = {
    "type": "function",
    "function": {
        "name": "resolve_base",
        "description": (
            "Decide which View to base the next operation on. "
            "You must call this before emit_delta each turn.\n\n"
            "Rules:\n"
            "- continue (default ~90% of turns): user refines/adds on latest result.\n"
            "- switch_version: user explicitly references a past version "
            '("go back to that one", "use the one about X"). '
            "Set target_view_id to the matching v_id.\n"
            "- switch_topic: user starts an unrelated new task. Base becomes empty.\n\n"
            "If user references a past version AND adds new requirements, "
            "pick switch_version here — the new requirements go into emit_delta."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["continue", "switch_version", "switch_topic"],
                    "description": (
                        "continue = extend HEAD; "
                        "switch_version = branch from specific View; "
                        "switch_topic = start fresh"
                    ),
                },
                "target_view_id": {
                    "type": "string",
                    "description": "Required when mode=switch_version. Ignored otherwise.",
                },
                "evidence": {
                    "type": "string",
                    "description": "One-sentence reasoning for this choice.",
                },
            },
            "required": ["mode", "evidence"],
        },
    },
}

EMIT_DELTA_TOOL = {
    "type": "function",
    "function": {
        "name": "emit_delta",
        "description": (
            "Classify the diff between the base View's instruction set and "
            "the user's current utterance. Only classify — do not enumerate cascade effects.\n\n"
            "Iron law: only reference instruction IDs shown in the base View's "
            "instruction list. IDs not in that list are not your concern.\n\n"
            "Judgment rules:\n"
            "- add: brand-new requirement not in the list.\n"
            "- replace [target_id, new_content]: user rewrites/refines an existing "
            "instruction in the same dimension (e.g. tone→tone, length→length).\n"
            "- drop [target_id]: user removes an instruction with no replacement.\n"
            "- replace vs drop+add: same dimension → one replace; unrelated → drop + add.\n"
            "- Uncertain? Output fewer operations. Empty delta is legal.\n"
            "- needs_gen=false only for pure acknowledgments that don't affect content."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "add": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "New instruction contents to add.",
                },
                "drop": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Instruction IDs to remove from the active set.",
                },
                "replace": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "target_id": {
                                "type": "string",
                                "description": "The instruction ID to replace.",
                            },
                            "new_content": {
                                "type": "string",
                                "description": "The new content for this instruction.",
                            },
                        },
                        "required": ["target_id", "new_content"],
                    },
                    "description": "Instructions to replace: same dimension rewrite.",
                },
                "needs_gen": {
                    "type": "boolean",
                    "description": "True if any add/drop/replace affects the artifact.",
                },
                "evidence": {
                    "type": "string",
                    "description": "Brief reasoning for this classification.",
                },
            },
            "required": ["add", "drop", "replace", "needs_gen", "evidence"],
        },
    },
}

# ── Prompt templates ──────────────────────────────────────────────────────────

RESOLVE_BASE_PROMPT = """\
You maintain a View DAG that tracks user instructions across a multi-turn conversation.
Each View is an immutable snapshot of the active instruction set at that point.

## All Views (chronological)

{all_views}

## Current User Utterance

{utterance}

## Decision

Pick ONE:
1. "HEAD" — user is continuing/refining the current topic (default).
2. A specific view ID (e.g. "v_002") — user explicitly references or reverts to an earlier state.
   Only choose this when the user CLEARLY points at a past version ("go back to", "the one about X").
3. "EMPTY" — user starts a completely unrelated new topic.

Output ONLY a JSON object:
{{"base": "HEAD" | "<view_id>" | "EMPTY", "evidence": "<one sentence>"}}
"""

DELTA_PROMPT = """\
You maintain a View DAG that tracks user instructions. Classify the diff for the current turn.

## Base View Instructions (with IDs)

{base_instructions}

## Conversation History (for context)

{conversation_history}

## Current User Utterance

{utterance}

## Classification Rules

- add: brand-new requirement not present above. This includes new topics, new constraints,
  new specific details the user introduces, even if related to existing instructions.
  IMPORTANT: If the user asks a new question or requests new information, this is an ADD,
  not "no change". The instruction should capture WHAT the model needs to do.
- drop: exact ID(s) from above that the user wants removed (no replacement).
- replace: user rewrites/refines an existing instruction in the same dimension.
  Use the target's exact ID and provide new_content.
  CRITICAL: When replacing, the new_content must include ALL details from the original
  instruction PLUS the user's changes. Do NOT lose any existing details.
- needs_gen: true if ANY add/drop/replace occurred, OR if the user asks a new question
  that requires generating content. false ONLY for pure acknowledgments ("ok", "thanks").
- IDs not in the list above are not your concern — ignore them.

Preserve ALL specifics: names, numbers, constraints, forbidden words. Never abstract them away.

Output ONLY a JSON object:
{{"add": ["...", ...], "drop": ["i_XXX", ...], "replace": [{{"target_id": "i_XXX", "new_content": "..."}}], "needs_gen": true|false, "evidence": "<brief>"}}
"""

TARGETING_PROMPT = """\
You maintain a View DAG that tracks user instructions. Decide which instructions to change.

## Base View Instructions (ID + summary)

{base_summaries}

## Current User Utterance

{utterance}

## Decision Rules

For each instruction, decide: keep, drop, or replace.
- add: brand-new requirement not present above. Provide the full instruction text.
  IMPORTANT: If the user asks a new question or requests new information, this is an ADD,
  not "no change". The instruction should capture WHAT the model needs to do.
- drop: the user explicitly removes an instruction (give the exact ID).
- replace: the user rewrites/refines an existing instruction (give the exact ID only, NOT the new content).
- If no changes are needed, output empty lists.
- Uncertain? Output fewer operations. Empty delta is legal.
- needs_gen: true if ANY add/drop/replace occurred, OR if the user asks a new question.
  false ONLY for pure acknowledgments ("ok", "thanks").

Output ONLY a JSON object:
{{"add": ["new instruction text 1", ...], "drop": ["i_XXX", ...], "replace_ids": ["i_XXX", ...], "needs_gen": true|false, "evidence": "<brief>"}}
"""

CONTENT_PROMPT = """\
You are replacing a single instruction in an instruction set. Produce the updated content.

## Original Instruction

{original_content}

## User's Utterance

{utterance}

## Rules

- Incorporate ALL of the user's requested changes into the instruction.
- PRESERVE all existing details from the original instruction that the user did NOT ask to change.
- Names, numbers, constraints, forbidden words — never lose them.
- Output ONLY a JSON object: {{"content": "the updated instruction text"}}
"""

ARTIFACT_PROMPT = """\
Generate content satisfying ALL of the following instructions.

## Active Instructions
{instructions}

## Previous Output (for reference)
{previous_artifact}

Generate a complete response that satisfies every instruction above."""

# ── Data structures ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Instruction:
    id: str
    content: str
    born_turn: int
    summary: str = ""


@dataclass(frozen=True)
class View:
    id: str
    turn: int
    parent: str | None
    instr_ids: frozenset[str]
    artifact: str


@dataclass
class Delta:
    add: list[str] = field(default_factory=list)
    drop: list[str] = field(default_factory=list)
    replace: list[dict] = field(default_factory=list)
    needs_gen: bool = False


class Machine:
    """Mutable state container: instruction pool + View DAG + head pointer."""

    def __init__(self) -> None:
        self.instrs: dict[str, Instruction] = {}
        self.views: dict[str, View] = {}
        self.head: str | None = None
        self._next_instr_id: int = 0
        self._next_view_id: int = 0
        self._current_turn: int = 0

    @staticmethod
    def _cheap_summary(content: str, max_len: int = 20) -> str:
        first_line = content.split("\n")[0].strip()
        if len(first_line) <= max_len:
            return first_line
        truncated = first_line[:max_len]
        last_space = truncated.rfind(" ")
        if last_space > 0:
            return truncated[:last_space] + "..."
        return truncated[:max_len - 3] + "..."

    def new_instr_id(self) -> str:
        self._next_instr_id += 1
        return f"i_{self._next_instr_id:03d}"

    def new_view_id(self) -> str:
        self._next_view_id += 1
        return f"v_{self._next_view_id:03d}"

    def add_instruction(self, content: str, turn: int, *, summary: str = "") -> Instruction:
        if not summary:
            summary = self._cheap_summary(content)
        instr = Instruction(id=self.new_instr_id(), content=content, born_turn=turn, summary=summary)
        self.instrs[instr.id] = instr
        return instr

    def get_head_view(self) -> View | None:
        return self.views.get(self.head) if self.head else None

    def get_view(self, vid: str) -> View | None:
        return self.views.get(vid)

    def commit(
        self,
        base: View | None,
        new_instr_ids: set[str],
        artifact: str,
    ) -> View:
        self._current_turn += 1
        view = View(
            id=self.new_view_id(),
            turn=self._current_turn,
            parent=base.id if base else None,
            instr_ids=frozenset(new_instr_ids),
            artifact=artifact,
        )
        self.views[view.id] = view
        self.head = view.id
        return view

    def update_artifact(self, view_id: str, artifact: str) -> None:
        old = self.views.get(view_id)
        if old is None:
            return
        self.views[view_id] = View(
            id=old.id,
            turn=old.turn,
            parent=old.parent,
            instr_ids=old.instr_ids,
            artifact=artifact,
        )

    def to_dict(self) -> dict:
        return {
            "instrs": {k: {"id": v.id, "content": v.content, "born_turn": v.born_turn, "summary": v.summary}
                       for k, v in self.instrs.items()},
            "views": {k: {"id": v.id, "turn": v.turn, "parent": v.parent,
                          "instr_ids": sorted(v.instr_ids), "artifact": v.artifact[:500]}
                      for k, v in self.views.items()},
            "head": self.head,
            "current_turn": self._current_turn,
        }


# ── Config ────────────────────────────────────────────────────────────────────


class TuringConfig(BaseModel):
    model_name: str = "anthropic/claude-sonnet-4-5-20250929"
    model_kwargs: dict[str, Any] = {}
    cost_tracking: str = "ignore_errors"
    mode: Literal["default", "tool"] = "default"
    injection_strategy: Literal["append", "replace"] = "append"
    auto_prompt_prefix: str = "[Turing View DAG Context]\n"
    resolve_base_prompt: str = RESOLVE_BASE_PROMPT
    delta_prompt: str = DELTA_PROMPT
    targeting_prompt: str = TARGETING_PROMPT
    content_prompt: str = CONTENT_PROMPT
    artifact_prompt: str = ARTIFACT_PROMPT


# ── Environment ───────────────────────────────────────────────────────────────


class TuringEnvironment:
    """Turing machine-style instruction tracking via append-only View DAG."""

    def __init__(self, *, config_class: type = TuringConfig, **kwargs):
        self.config = config_class(**kwargs)
        self.machine = Machine()
        self._get_messages: Callable[[], list[dict]] | None = None
        self._internal_model = None
        self._internal_log: list[dict] = []

        # Auto-mode dedup
        self._last_auto_user_idx: int | None = None
        self._last_auto_user_content: str = ""
        self._last_auto_summary: str = ""

        # Tool-mode bridge: store resolved base between calls
        self._last_resolved_base_id: str | None = None
        # Track latest view for on_model_response artifact update
        self._last_new_view_id: str | None = None

    def set_get_messages(self, fn: Callable[[], list[dict]]) -> None:
        self._get_messages = fn

    # ── Internal LLM ──────────────────────────────────────────────────────

    def _get_internal_model(self):
        if self._internal_model is None:
            from miniagent.models.litellm_model import LitellmModel
            self._internal_model = LitellmModel(
                model_name=self.config.model_name,
                model_kwargs=self.config.model_kwargs,
                cost_tracking=self.config.cost_tracking,
                tools=[],
            )
        return self._internal_model

    def _call_llm(self, prompt: str, system_msg: str = "You are an instruction tracking assistant. Output ONLY the requested JSON.") -> str:
        model = self._get_internal_model()
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ]
        entry = {"timestamp": time.time(), "prompt": prompt}
        try:
            response = model.query(messages)
            raw = response.get("content", "") or ""
            entry["response"] = raw
            entry["cost"] = response.get("extra", {}).get("cost", 0.0)
            return raw
        except Exception as e:
            entry["error"] = str(e)
            logger.error(f"Turing internal LLM call failed: {e}")
            return ""
        finally:
            self._internal_log.append(entry)

    @staticmethod
    def _parse_json(response: str) -> dict | None:
        response = response.strip()
        # Try direct parse first
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass
        # Find the last JSON object in the response.
        # Models like Qwen3 produce thinking text before the actual JSON,
        # and may contain incomplete JSON fragments earlier. The last
        # well-formed {...} block is the intended output.
        candidates = list(re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response, re.DOTALL))
        for match in reversed(candidates):
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
        # Broader fallback: find last {...} block and try to parse
        depth = 0
        last_end = -1
        for i in range(len(response) - 1, -1, -1):
            if response[i] == '}':
                if depth == 0:
                    last_end = i + 1
                depth += 1
            elif response[i] == '{':
                depth -= 1
                if depth == 0 and last_end > i:
                    try:
                        return json.loads(response[i:last_end])
                    except json.JSONDecodeError:
                        last_end = -1
        return None

    # ── OP-A: RESOLVE_BASE ────────────────────────────────────────────────

    def _resolve_base(self, utterance: str) -> tuple[View | None, str]:
        """LLM decides which View to branch from. Returns (base_view, evidence)."""
        if not self.machine.views:
            return None, "empty machine"

        all_views = self._format_all_views()
        prompt = self.config.resolve_base_prompt.format(
            all_views=all_views,
            utterance=utterance,
        )
        raw = self._call_llm(prompt)
        parsed = self._parse_json(raw)

        if parsed is None:
            return self.machine.get_head_view(), "parse fallback to HEAD"

        base_key = parsed.get("base", "HEAD")
        evidence = parsed.get("evidence", "")

        if base_key == "EMPTY":
            return None, evidence
        if base_key == "HEAD" or base_key is None:
            return self.machine.get_head_view(), evidence

        view = self.machine.get_view(base_key)
        if view is None:
            logger.warning(f"resolve_base: unknown view {base_key}, falling back to HEAD")
            return self.machine.get_head_view(), f"unknown {base_key}, fallback to HEAD"
        return view, evidence

    # ── OP-B: DELTA (two-phase) ────────────────────────────────────────────

    def _compute_delta(self, base: View | None, utterance: str) -> Delta:
        """Two-phase DELTA: targeting (summaries) then per-target content."""
        # Phase 1: targeting — decide WHAT to change
        targeting = self._compute_delta_targeting(base, utterance)

        # Phase 2: content — per replace target, generate new_content
        replace = []
        for target_id in targeting["replace_ids"]:
            new_content = self._compute_delta_content(target_id, utterance)
            if new_content:
                replace.append({"target_id": target_id, "new_content": new_content})

        return Delta(
            add=targeting["add"],
            drop=targeting["drop"],
            replace=replace,
            needs_gen=targeting["needs_gen"],
        )

    def _compute_delta_targeting(self, base: View | None, utterance: str) -> dict:
        """Phase 1: Decide which instructions to add/drop/replace (IDs only).

        Uses summaries only — no conversation history, no full content.
        Returns dict with: add (list[str]), drop (list[id]), replace_ids (list[id]),
        needs_gen (bool), evidence (str).
        """
        base_summaries = self._format_view_summaries(base) if base else "(empty)"
        prompt = self.config.targeting_prompt.format(
            base_summaries=base_summaries,
            utterance=utterance,
        )
        raw = self._call_llm(prompt)
        parsed = self._parse_json(raw)

        if parsed is None:
            return {"add": [], "drop": [], "replace_ids": [], "needs_gen": False, "evidence": "parse failure"}

        base_ids = base.instr_ids if base else frozenset()

        drop = [d for d in parsed.get("drop", []) if d in base_ids]
        replace_ids = [r for r in parsed.get("replace_ids", []) if r in base_ids]

        return {
            "add": parsed.get("add", []),
            "drop": drop,
            "replace_ids": replace_ids,
            "needs_gen": parsed.get("needs_gen", True),
            "evidence": parsed.get("evidence", ""),
        }

    def _compute_delta_content(self, target_id: str, utterance: str) -> str:
        """Phase 2: Generate new_content for a single replace target.

        Only sees that one instruction's full content + the user utterance.
        Returns the new instruction content as plain text.
        """
        instr = self.machine.instrs.get(target_id)
        if instr is None:
            return ""

        prompt = self.config.content_prompt.format(
            original_content=instr.content,
            utterance=utterance,
        )
        raw = self._call_llm(
            prompt,
            system_msg="You are an instruction editing assistant. Output ONLY a JSON object with the updated instruction text.",
        )
        parsed = self._parse_json(raw)
        if parsed and isinstance(parsed, dict) and "content" in parsed:
            return str(parsed["content"])
        # Fallback for Qwen3 thinking output: find the last substantive paragraph
        # after the thinking analysis section
        return self._extract_content_after_thinking(raw)

    @staticmethod
    def _extract_content_after_thinking(text: str) -> str:
        """Extract the actual content from LLM output that has Qwen3-style thinking prefix.

        The thinking section is structured analysis (numbered steps, bullets, headers).
        The actual instruction content is typically the last non-empty line in the response,
        or the last paragraph block. We find the last non-empty line that is long enough
        to be real content (>40 chars), searching from the end.
        """
        lines = text.strip().split("\n")
        # Search backwards for the last substantive line
        for line in reversed(lines):
            stripped = line.strip()
            if len(stripped) > 40:
                return stripped
        # Fallback: return last non-empty line
        for line in reversed(lines):
            stripped = line.strip()
            if stripped:
                return stripped
        return text.strip()

    # ── OP-C: COMMIT ──────────────────────────────────────────────────────

    def _commit(self, base: View | None, delta: Delta, utterance: str) -> View:
        """Deterministic commit. Computes next instr_ids, generates artifact if needed."""
        turn = self.machine._current_turn + 1

        # Create new instructions for add
        new_add_ids: set[str] = set()
        for content in delta.add:
            instr = self.machine.add_instruction(content, turn)
            new_add_ids.add(instr.id)

        # Create new instructions for replace (old id removed, new id added)
        new_replace_ids: set[str] = set()
        for r in delta.replace:
            old_instr = self.machine.instrs.get(r["target_id"])
            summary = old_instr.summary if old_instr else ""
            instr = self.machine.add_instruction(r["new_content"], turn, summary=summary)
            new_replace_ids.add(instr.id)

        # Compute next instruction set
        base_ids = base.instr_ids if base else frozenset()
        drop_ids = frozenset(delta.drop)
        replace_old_ids = frozenset(r["target_id"] for r in delta.replace)

        next_ids = (base_ids - drop_ids - replace_old_ids) | new_add_ids | new_replace_ids

        # Determine artifact
        if not delta.needs_gen and base is not None:
            artifact = base.artifact
        elif delta.needs_gen:
            artifact = self._generate_artifact(next_ids, base.artifact if base else "")
        else:
            artifact = ""

        return self.machine.commit(base, next_ids, artifact)

    def _generate_artifact(self, instr_ids: frozenset[str], previous_artifact: str) -> str:
        """LLM generates artifact from instruction set."""
        instructions = "\n".join(
            f"- [{iid}] {self.machine.instrs[iid].content}"
            for iid in sorted(instr_ids)
            if iid in self.machine.instrs
        )
        if not instructions:
            return ""
        prompt = self.config.artifact_prompt.format(
            instructions=instructions,
            previous_artifact=previous_artifact[:2000] if previous_artifact else "(none)",
        )
        return self._call_llm(prompt, system_msg="You are a helpful assistant. Generate content satisfying all instructions.")

    # ── Helpers ────────────────────────────────────────────────────────────

    def _format_view_instructions(self, view: View | None) -> str:
        if view is None:
            return "(empty)"
        lines = []
        for iid in sorted(view.instr_ids):
            instr = self.machine.instrs.get(iid)
            if instr:
                lines.append(f"- [{iid}] {instr.content}")
        return "\n".join(lines) if lines else "(empty)"

    def _format_view_summaries(self, view: View | None) -> str:
        """Format instruction IDs + summaries only (for targeting phase)."""
        if view is None:
            return "(empty)"
        lines = []
        for iid in sorted(view.instr_ids):
            instr = self.machine.instrs.get(iid)
            if instr:
                lines.append(f"- [{iid}] {instr.summary or self.machine._cheap_summary(instr.content)}")
        return "\n".join(lines) if lines else "(empty)"

    def _format_view_summary(self, view: View) -> str:
        instr_preview = "; ".join(
            self.machine.instrs[iid].content[:40]
            for iid in sorted(view.instr_ids)
            if iid in self.machine.instrs
        )
        artifact_preview = view.artifact[:80].replace("\n", " ") if view.artifact else "(empty)"
        return f"- {view.id} (turn {view.turn}): instructions=[{instr_preview}] artifact=\"{artifact_preview}...\""

    def _format_all_views(self) -> str:
        if not self.machine.views:
            return "(no views yet)"
        head_id = self.machine.head
        lines = []
        for vid in sorted(self.machine.views):
            view = self.machine.views[vid]
            marker = " ← HEAD" if vid == head_id else ""
            lines.append(self._format_view_summary(view) + marker)
        return "\n".join(lines)

    def _get_conversation_history(self) -> str:
        """Build a compressed conversation history from messages for DELTA context."""
        if self._get_messages is None:
            return "(no conversation history available)"
        messages = self._get_messages()
        if not messages:
            return "(no conversation history available)"
        lines = []
        for msg in messages:
            role = msg.get("role", "")
            if role not in ("user", "assistant"):
                continue
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
            content = str(content)
            # Strip injected Turing context to avoid recursion
            if "[Turing View DAG Context]" in content:
                content = content.split("[Turing View DAG Context]")[0].strip()
            if not content:
                continue
            # Truncate long messages
            if len(content) > 200:
                content = content[:200] + "..."
            lines.append(f"{role}: {content}")
        return "\n".join(lines) if lines else "(no conversation history available)"

    def _format_context_summary(self, view: View | None) -> str:
        """Format instruction context for injection into user message."""
        if view is None:
            return "No active instructions."
        lines = [f"## Active View: {view.id} (turn {view.turn})\n"]
        if view.instr_ids:
            lines.append("Active instructions:")
            for iid in sorted(view.instr_ids):
                instr = self.machine.instrs.get(iid)
                if instr:
                    lines.append(f"  [{iid}] {instr.content}")
        else:
            lines.append("(no active instructions)")
        return "\n".join(lines)

    @staticmethod
    def _latest_user_index_and_content(messages: list[dict]) -> tuple[int, str] | None:
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                return idx, str(content)
        return None

    @staticmethod
    def _get_last_user_content(messages: list[dict]) -> str:
        result = TuringEnvironment._latest_user_index_and_content(messages)
        return result[1] if result else ""

    def _inject_into_latest_user(self, messages: list[dict], summary: str) -> list[dict]:
        out = [dict(m) for m in messages]
        latest = self._latest_user_index_and_content(out)
        if latest is None:
            return messages
        idx, content = latest
        if self.config.injection_strategy == "replace":
            out[idx]["content"] = f"{self.config.auto_prompt_prefix}{summary}"
        else:
            out[idx]["content"] = f"{content}\n\n{self.config.auto_prompt_prefix}{summary}"
        return out

    def _make_output(self, output_text: str, *, returncode: int = 0) -> dict[str, Any]:
        return {"output": output_text, "returncode": returncode, "exception_info": "", "extra": {"visible": True}}

    # ── Environment interface ──────────────────────────────────────────────

    def get_tools(self) -> list[dict]:
        if self.config.mode == "tool":
            return [RESOLVE_BASE_TOOL, EMIT_DELTA_TOOL]
        return []

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        tool_name = action.get("tool", "bash")
        if tool_name == "bash":
            return {"output": action.get("command", ""), "returncode": 0, "exception_info": ""}

        args = action.get("args", {})

        if tool_name == "resolve_base":
            return self._execute_resolve_base(args)

        if tool_name == "emit_delta":
            return self._execute_emit_delta(args)

        return self._make_output(f"Unknown tool: {tool_name}", returncode=1)

    def _execute_resolve_base(self, args: dict) -> dict[str, Any]:
        """Tool-mode: agent calls resolve_base. Store base for subsequent emit_delta."""
        mode = args.get("mode", "continue")
        target_view_id = args.get("target_view_id")
        evidence = args.get("evidence", "")

        if mode == "switch_topic":
            self._last_resolved_base_id = None
        elif mode == "switch_version" and target_view_id:
            if target_view_id in self.machine.views:
                self._last_resolved_base_id = target_view_id
            else:
                logger.warning(f"resolve_base: unknown view {target_view_id}, falling back to HEAD")
                self._last_resolved_base_id = self.machine.head
        else:  # continue
            self._last_resolved_base_id = self.machine.head

        base = self.machine.get_view(self._last_resolved_base_id) if self._last_resolved_base_id else None
        summary = self._format_context_summary(base)
        return self._make_output(f"Base resolved: {self._last_resolved_base_id or 'EMPTY'}\n{summary}")

    def _execute_emit_delta(self, args: dict) -> dict[str, Any]:
        """Tool-mode: agent calls emit_delta. Build Delta and commit.

        In tool mode, artifact generation is deferred to the model's response
        (via on_model_response). We commit with empty artifact here.
        """
        delta = Delta(
            add=args.get("add", []),
            drop=args.get("drop", []),
            replace=args.get("replace", []),
            needs_gen=args.get("needs_gen", True),
        )

        # Validate: filter drop/replace IDs to base view's active set
        base = self.machine.get_view(self._last_resolved_base_id) if self._last_resolved_base_id else None
        base_ids = base.instr_ids if base else frozenset()
        delta.drop = [d for d in delta.drop if d in base_ids]
        delta.replace = [r for r in delta.replace if r.get("target_id", "") in base_ids]

        # Compute next instruction set (same logic as _commit, minus artifact generation)
        turn = self.machine._current_turn + 1
        new_add_ids: set[str] = set()
        for content in delta.add:
            instr = self.machine.add_instruction(content, turn)
            new_add_ids.add(instr.id)
        new_replace_ids: set[str] = set()
        for r in delta.replace:
            old_instr = self.machine.instrs.get(r["target_id"])
            r_summary = old_instr.summary if old_instr else ""
            instr = self.machine.add_instruction(r["new_content"], turn, summary=r_summary)
            new_replace_ids.add(instr.id)

        next_ids = (
            (base.instr_ids if base else frozenset())
            - frozenset(delta.drop)
            - frozenset(r["target_id"] for r in delta.replace)
            | new_add_ids
            | new_replace_ids
        )

        # In tool mode, artifact is filled by on_model_response
        artifact = base.artifact if base and not delta.needs_gen else ""
        new_view = self.machine.commit(base, next_ids, artifact)
        self._last_new_view_id = new_view.id

        summary = self._format_context_summary(new_view)
        return self._make_output(f"Committed {new_view.id}\n{summary}")

    def prepare_model_messages(self, messages: list[dict], _template_vars: dict | None = None) -> list[dict]:
        """Auto-mode: run OP-A/B/C and inject instruction context."""
        if self.config.mode != "default":
            return messages

        latest = self._latest_user_index_and_content(messages)
        if latest is None:
            return messages
        idx, content = latest

        # Dedup: skip if same user message already processed
        if idx == self._last_auto_user_idx and content == self._last_auto_user_content:
            if not self._last_auto_summary:
                return messages
            return self._inject_into_latest_user(messages, self._last_auto_summary)

        # OP-A: resolve base
        base, _evidence = self._resolve_base(content)

        # OP-B: compute delta
        delta = self._compute_delta(base, content)

        # OP-C: commit
        new_view = self._commit(base, delta, content)
        self._last_new_view_id = new_view.id

        # Build summary and inject
        self._last_auto_summary = self._format_context_summary(new_view)
        self._last_auto_user_idx = idx
        self._last_auto_user_content = content

        if not self._last_auto_summary:
            return messages
        return self._inject_into_latest_user(messages, self._last_auto_summary)

    def on_model_response(self, messages: list[dict], response: dict) -> None:
        """Update the latest View's artifact with the model's actual response."""
        if self._last_new_view_id is None:
            return

        assistant_content = response.get("content", "")
        if isinstance(assistant_content, list):
            assistant_content = " ".join(
                c.get("text", "") for c in assistant_content if isinstance(c, dict)
            )
        if not assistant_content:
            return

        self.machine.update_artifact(self._last_new_view_id, assistant_content)
        self._last_new_view_id = None

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        head = self.machine.get_head_view()
        active_count = len(head.instr_ids) if head else 0
        mode_hint = (
            "Turing View DAG tracking is automatic. No tool call needed."
            if self.config.mode == "default"
            else "Turing View DAG tracking is tool-driven. Call resolve_base then emit_delta."
        )
        return {
            "turing_view_count": len(self.machine.views),
            "turing_active_instructions": active_count,
            "turing_head_view": self.machine.head or "none",
            "turing_instruction_count": len(self.machine.instrs),
            "turing_mode": self.config.mode,
            "turing_prompt_hint": mode_hint,
            "_suppress_tools": self.config.mode == "default",
        }

    def serialize(self) -> dict:
        data = {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            },
            "machine": self.machine.to_dict(),
        }
        if self._internal_log:
            data["internal_log"] = self._internal_log
        return data
