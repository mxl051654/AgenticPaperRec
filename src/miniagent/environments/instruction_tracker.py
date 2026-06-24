"""Instruction tracking environment.

Supports two modes:
- tool: behaves like a callable tool (`track_instructions`)
- default: auto-runs after user input and injects tracking result into user context
"""

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ── Tool schema ──────────────────────────────────────────────────────────────

TRACK_INSTRUCTIONS_TOOL = {
    "type": "function",
    "function": {
        "name": "track_instructions",
        "description": (
            "Analyze conversation history, extract and maintain a list of user instructions. "
            "Returns a prioritized instruction list with completion status, supports editing and version rollback."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": ["full", "latest"],
                    "description": "Analysis scope: full=all conversation history, latest=most recent turn only",
                },
                "edit": {
                    "type": "object",
                    "description": "Optional: edit operation on the current instruction list",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["update_status", "update_priority", "remove", "rollback"],
                            "description": "Edit action type",
                        },
                        "instruction_id": {
                            "type": "integer",
                            "description": "Target instruction ID (for rollback, this is the version number)",
                        },
                        "value": {
                            "type": "string",
                            "description": "New value (status: pending/in_progress/finished, priority: critical/high/medium/low)",
                        },
                    },
                    "required": ["action"],
                },
            },
            "required": ["scope"],
        },
    },
}

# ── Default analysis prompt ─────────────────────────────────────────────────

DEFAULT_ANALYSIS_PROMPT = """You maintain a list of user instructions across a multi-turn conversation.

## Inputs

### Previous Instructions
{prior_instructions}

### Last Assistant Response
{last_assistant}

### Current User Message
{current_user}

## Rules

**Extract instructions with FULL detail.** Bad: "help with gardening". Good: "advise on growing rare heirloom tomatoes on apartment balcony using containers". Always preserve: specific items, names, numbers, constraints, forbidden words, user identity details, allergies, preferences. These details are critical — never abstract them away.

**Types of instructions to track:**
- Explicit requests ("advise me on X", "write an email about Y")
- Constraints & rules ("avoid the word X", "do NOT mention Y", "respond as Z")
- User attributes (allergies, preferences, background, circumstances)
- Corrections ("actually, I changed my mind", "no, I meant X instead")

**Priority:**
- critical: Negative constraints ("avoid X"), persona rules, standing attributes (allergies, banned words). These must persist across ALL turns.
- high: The user's current explicit request.
- medium: Ongoing tasks not yet completed.
- low: Minor preferences or casually mentioned items.

**Status:**
- finished: The assistant fully addressed this in its last response.
- in_progress: The assistant partially addressed this.
- pending: Not yet addressed.

**Status review:** Check the Last Assistant Response against each prior instruction. If the assistant clearly completed a task, mark it finished. If the user corrects or retracts something, update accordingly.

**First turn (no prior instructions):** Extract ALL user attributes, constraints, and requests from the user message. Include user background details as separate instructions with critical priority.

## Output

One line per instruction: `<id> | <content> | <priority> | <status>`
- Reuse existing IDs for carried-over instructions. New IDs = max existing ID + 1.
- Output ONLY instruction lines. No headers, no explanation."""

COT_AUTO_ANALYSIS_PROMPT = """You maintain a list of user instructions across a multi-turn conversation.

## Inputs

### Previous Instructions
{prior_instructions}

### Last Assistant Response
{last_assistant}

### Current User Message
{current_user}

## Your Task

First, REASON step-by-step about what changed. Then output the updated instruction list.

## Step 1: Reason About Changes

Think through each question:

1. **Review prior instructions**: What does each existing instruction say? What is its current status?
2. **Analyze the Last Assistant Response**: Did the assistant complete any pending or in-progress instructions? Mark them finished. Did it partially address something? Mark it in_progress.
3. **Analyze the Current User Message**:
   - Is this a NEW request? Create a new instruction.
   - Is this a CORRECTION or retraction ("actually, I changed my mind", "no, I meant X instead")? Update the affected instruction content to reflect the correction. Remove or replace the superseded version — do NOT keep both.
   - Is this an EDIT or refinement of a prior instruction? Update the original instruction content to the final version. Only keep the LATEST version.
   - Does it introduce new constraints (negative constraints, persona rules, forbidden words, user attributes)? Add them as critical priority.
4. **Final check**: After processing all changes, does the instruction list contain only instructions that are currently valid? Superseded instructions should be removed, corrected ones should contain only the latest content.

## Step 2: Output Updated Instructions

**Extraction rules:**
- Extract instructions with FULL detail. Bad: "help with gardening". Good: "advise on growing rare heirloom tomatoes on apartment balcony using containers". Always preserve: specific items, names, numbers, constraints, forbidden words, user identity details, allergies, preferences.

**Priority:**
- critical: Negative constraints ("avoid X"), persona rules, standing attributes (allergies, banned words). Persist across ALL turns.
- high: The user's current explicit request.
- medium: Ongoing tasks not yet completed.
- low: Minor preferences or casually mentioned items.

**Status:**
- finished: The assistant fully addressed this in its last response.
- in_progress: The assistant partially addressed this.
- pending: Not yet addressed.

**First turn (no prior instructions):** Extract ALL user attributes, constraints, and requests. Include user background details as separate instructions with critical priority.

## Output Format

First write your reasoning, then output the instruction list between <<<INSTRUCTIONS and >>> markers.

Example:

Reasoning:
- Instruction #1: The user corrects this to say "use Spanish" instead of "use French". I will update #1 to the corrected version.
- Instruction #2: The assistant addressed this. Mark as finished.
- The current message introduces a new request about X. I will add it as #3.

<<<INSTRUCTIONS
1 | Use Spanish for all responses | critical | pending
2 | Write a summary of climate change | high | finished
3 | Advise on growing rare heirloom tomatoes on apartment balcony using containers | high | pending
>>>INSTRUCTIONS

Now produce your analysis:"""

# ── Data structures ─────────────────────────────────────────────────────────


@dataclass
class Instruction:
    id: int
    content: str
    priority: str = "medium"
    status: str = "pending"
    created_version: int = 1
    updated_version: int = 1


@dataclass
class InstructionVersion:
    version: int
    timestamp: float
    instructions: list[Instruction] = field(default_factory=list)
    changelog: str = ""


# ── Config ───────────────────────────────────────────────────────────────────


class InstructionTrackerConfig(BaseModel):
    model_name: str = "anthropic/claude-sonnet-4-5-20250929"
    """LLM model for instruction analysis."""
    model_kwargs: dict[str, Any] = {}
    """Additional kwargs passed to the internal LitellmModel."""
    cost_tracking: str = "ignore_errors"
    """Cost tracking mode for the internal model."""
    analysis_prompt: str = DEFAULT_ANALYSIS_PROMPT
    """Prompt template for instruction extraction."""
    analysis_prompt_file: str = ""
    """Path to a file containing the analysis prompt. Overrides analysis_prompt if set."""
    analysis_mode: Literal["direct", "cot"] = "direct"
    """Analysis mode: 'direct' parses pipe-delimited lines, 'cot' extracts from a delimited block after reasoning."""
    mode: Literal["default", "tool"] = "default"
    """Execution mode. default=auto-inject, tool=explicit tool calling."""
    injection_strategy: Literal["append", "replace"] = "append"
    """How to apply auto analysis to latest user input in default mode."""
    auto_prompt_prefix: str = (
        "[Instruction Context - prioritize these in your response]\n"
    )
    auto_prompt_prefix_file: str = ""
    """Path to a file containing the auto_prompt_prefix. Overrides auto_prompt_prefix if set."""

    def model_post_init(self, __context: Any) -> None:
        if self.analysis_prompt_file:
            Path(self.analysis_prompt_file).expanduser().read_text().strip()  # validate
        if self.auto_prompt_prefix_file:
            Path(self.auto_prompt_prefix_file).expanduser().read_text().strip()

    def get_analysis_prompt(self) -> str:
        if self.analysis_prompt_file:
            return Path(self.analysis_prompt_file).expanduser().read_text().strip()
        if self.analysis_mode == "cot" and self.analysis_prompt == DEFAULT_ANALYSIS_PROMPT:
            return COT_AUTO_ANALYSIS_PROMPT
        return self.analysis_prompt

    def get_auto_prompt_prefix(self) -> str:
        if self.auto_prompt_prefix_file:
            return Path(self.auto_prompt_prefix_file).expanduser().read_text().strip()
        return self.auto_prompt_prefix


# ── Environment ──────────────────────────────────────────────────────────────


class InstructionTrackerEnvironment:
    """Environment with instruction tracking tool.

    The tool analyzes conversation history via an internal LLM call,
    extracts user instructions, and maintains a versioned instruction list.
    """

    def __init__(self, *, config_class: type = InstructionTrackerConfig, **kwargs):
        self.config = config_class(**kwargs)
        self._versions: list[InstructionVersion] = []
        self._get_messages: Callable[[], list[dict]] | None = None
        self._internal_log: list[dict] = []
        self._last_auto_user_idx: int | None = None
        self._last_auto_user_content: str = ""
        self._last_auto_summary: str = ""

        # Lazy-init the internal model (avoid import-time side effects)
        self._internal_model = None

    def set_get_messages(self, fn: Callable[[], list[dict]]) -> None:
        """Inject a callable that returns the current agent messages."""
        self._get_messages = fn

    def _get_internal_model(self):
        if self._internal_model is None:
            from miniagent.models.litellm_model import LitellmModel

            self._internal_model = LitellmModel(
                model_name=self.config.model_name,
                model_kwargs=self.config.model_kwargs,
                cost_tracking=self.config.cost_tracking,
                tools=[],  # pure text mode, no tool calls
            )
        return self._internal_model

    # ── Environment interface ────────────────────────────────────────────

    def get_tools(self) -> list[dict]:
        """Tools determined by mode: tool mode returns tool list, default mode returns empty."""
        if self.config.mode == "tool":
            return [TRACK_INSTRUCTIONS_TOOL]
        return []

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        tool_name = action.get("tool", "bash")
        if tool_name == "bash":
            return {"output": action.get("command", ""), "returncode": 0, "exception_info": ""}

        if tool_name != "track_instructions":
            return {
                "output": json.dumps({"error": f"Unknown tool: {tool_name}"}),
                "returncode": 1,
                "exception_info": f"Unknown tool: {tool_name}",
            }

        args = action.get("args", {})
        scope = args.get("scope", "full")
        edit = args.get("edit")

        if edit:
            return self._edit(edit)

        return self._track()

    def prepare_model_messages(self, messages: list[dict], _template_vars: dict | None = None) -> list[dict]:
        """Auto-execute tracking in default mode and inject to latest user message."""
        if self.config.mode != "default":
            return messages
        latest = self._latest_user_index_and_content(messages)
        if latest is None:
            return messages
        idx, content = latest
        if idx != self._last_auto_user_idx or content != self._last_auto_user_content:
            out = self._track()
            self._last_auto_summary = out.get("output", "")
            self._last_auto_user_idx = idx
            self._last_auto_user_content = content
        if not self._last_auto_summary:
            return messages
        return self._inject_into_latest_user(messages, self._last_auto_summary)

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        current = self._versions[-1] if self._versions else None
        active = sum(1 for i in current.instructions if i.status != "finished") if current else 0
        finished = len(current.instructions) - active if current else 0
        mode_hint = (
            "Instruction tracking is automatic in current mode. No tool call needed."
            if self.config.mode == "default"
            else "Instruction tracking is tool-driven. Call track_instructions when needed."
        )
        return {
            "instruction_summary": self._format_output(current) if current else "No instructions tracked yet.",
            "instruction_count": len(current.instructions) if current else 0,
            "instruction_active": active,
            "instruction_finished": finished,
            "instruction_version": current.version if current else 0,
            "itracker_auto_mode": self.config.mode,
            "itracker_auto_prompt_hint": mode_hint,
            "_suppress_tools": self.config.mode == "default",
        }

    def serialize(self) -> dict:
        data = {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }
        if self._versions:
            data["instruction_versions"] = [
                {"version": v.version, "timestamp": v.timestamp, "instructions": [asdict(i) for i in v.instructions], "changelog": v.changelog}
                for v in self._versions
            ]
        if self._internal_log:
            data["internal_log"] = self._internal_log
        return data

    # ── Internal: track ──────────────────────────────────────────────────

    def _track(self) -> dict[str, Any]:
        all_messages = self._get_messages() if self._get_messages else []
        if not all_messages:
            return self._make_output("No conversation history available yet.", returncode=0)

        # Build analysis context
        prior_instructions_text = self._format_prior_instructions()
        last_assistant = self._get_last_assistant_content(all_messages)
        current_user = self._get_last_user_content(all_messages)

        if not current_user:
            return self._make_output("No user message to analyze.", returncode=0)

        prompt = self.config.get_analysis_prompt().format(
            prior_instructions=prior_instructions_text,
            last_assistant=last_assistant,
            current_user=current_user,
        )

        # Call internal LLM
        model = self._get_internal_model()
        if self.config.analysis_mode == "cot":
            system_msg = "You are an instruction tracking assistant. First reason step-by-step about changes, then output instructions between <<<INSTRUCTIONS and >>> markers."
        else:
            system_msg = "You are an instruction tracking assistant. Output strictly in the specified format."
        llm_messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ]

        timestamp = time.time()
        internal_entry = {
            "visible": False,
            "type": "llm_call",
            "timestamp": timestamp,
        }

        try:
            response = model.query(llm_messages)
            raw_response = response.get("content", "") or ""
            internal_entry["prompt"] = prompt
            internal_entry["response"] = raw_response
            internal_entry["cost"] = response.get("extra", {}).get("cost", 0.0)
        except Exception as e:
            internal_entry["error"] = str(e)
            self._internal_log.append(internal_entry)
            return self._make_output(f"Error analyzing instructions: {e}", returncode=1, internal_log=[internal_entry])

        # Parse LLM response into instructions
        if self.config.analysis_mode == "cot":
            new_instructions, reasoning_text = self._parse_cot_instructions(raw_response)
            internal_entry["cot_reasoning"] = reasoning_text
        else:
            new_instructions = self._parse_instructions(raw_response)
        prev_version = self._versions[-1] if self._versions else None
        new_version_num = (prev_version.version + 1) if prev_version else 1

        # Merge: the LLM output should include carried-forward instructions with updated statuses
        if prev_version:
            new_instructions = self._merge_instructions(prev_version.instructions, new_instructions)

        changelog = self._compute_changelog(prev_version, new_instructions, new_version_num)
        version = InstructionVersion(
            version=new_version_num,
            timestamp=timestamp,
            instructions=new_instructions,
            changelog=changelog,
        )
        self._versions.append(version)
        self._internal_log.append(internal_entry)

        output_text = self._format_output(version)
        return self._make_output(output_text, returncode=0, internal_log=[internal_entry])

    # ── Internal: edit ───────────────────────────────────────────────────

    def _edit(self, edit_spec: dict) -> dict[str, Any]:
        action = edit_spec.get("action", "")

        if action == "rollback":
            return self._rollback(edit_spec)

        if not self._versions:
            return self._make_output("No instruction list to edit. Call track_instructions first.", returncode=1)

        current = self._versions[-1]
        instruction_id = edit_spec.get("instruction_id")
        value = edit_spec.get("value", "")

        # Deep copy instructions for new version
        updated = []
        for inst in current.instructions:
            i = Instruction(
                id=inst.id,
                content=inst.content,
                priority=inst.priority,
                status=inst.status,
                created_version=inst.created_version,
                updated_version=inst.updated_version,
            )
            if i.id == instruction_id:
                if action == "update_status" and value in ("pending", "in_progress", "finished"):
                    i.status = value
                elif action == "update_priority" and value in ("critical", "high", "medium", "low"):
                    i.priority = value
                elif action == "remove":
                    continue
                else:
                    return self._make_output(f"Invalid edit: action={action}, value={value}", returncode=1)
                i.updated_version = current.version + 1
            updated.append(i)

        new_version = InstructionVersion(
            version=current.version + 1,
            timestamp=time.time(),
            instructions=updated,
            changelog=f"{action} #{instruction_id}" + (f" → {value}" if value else ""),
        )
        self._versions.append(new_version)

        return self._make_output(self._format_output(new_version), returncode=0)

    def _rollback(self, edit_spec: dict) -> dict[str, Any]:
        target_version = edit_spec.get("instruction_id") or edit_spec.get("value")
        if target_version is not None:
            target_version = int(target_version)

        if not self._versions:
            return self._make_output("No versions to rollback to.", returncode=1)

        # Find the target version
        target = None
        for v in self._versions:
            if v.version == target_version:
                target = v
                break

        if target is None:
            return self._make_output(f"Version {target_version} not found. Available: v1-v{self._versions[-1].version}", returncode=1)

        # Create new version as a copy of the target
        rolled_back = InstructionVersion(
            version=self._versions[-1].version + 1,
            timestamp=time.time(),
            instructions=[
                Instruction(
                    id=i.id, content=i.content, priority=i.priority, status=i.status,
                    created_version=i.created_version, updated_version=self._versions[-1].version + 1,
                )
                for i in target.instructions
            ],
            changelog=f"rollback to v{target_version}",
        )
        self._versions.append(rolled_back)

        return self._make_output(self._format_output(rolled_back), returncode=0)

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _get_last_user_content(messages: list[dict]) -> str:
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                content = messages[i].get("content", "")
                if isinstance(content, list):
                    content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                return str(content)
        return ""

    @staticmethod
    def _get_last_assistant_content(messages: list[dict]) -> str:
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "assistant":
                content = messages[i].get("content", "")
                if isinstance(content, list):
                    content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                return str(content)
        return ""

    def _format_prior_instructions(self) -> str:
        if not self._versions:
            return "(No prior instructions — this is the first turn.)"
        latest = self._versions[-1]
        if not latest.instructions:
            return "(No prior instructions — this is the first turn.)"
        lines = []
        for inst in latest.instructions:
            lines.append(f"- [{inst.id}] {inst.content} [{inst.priority}] [{inst.status}]")
        return "\n".join(lines)

    @staticmethod
    def _parse_instructions(raw_response: str) -> list[Instruction]:
        instructions = []
        for line in raw_response.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            # Try to parse "id | content | priority | status" format
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2:
                try:
                    inst_id = int(parts[0].strip().lstrip("-").strip())
                    content = parts[1].strip()
                    priority = parts[2].strip().lower() if len(parts) > 2 else "medium"
                    status = parts[3].strip().lower() if len(parts) > 3 else "pending"
                    if priority not in ("critical", "high", "medium", "low"):
                        priority = "medium"
                    if status not in ("pending", "in_progress", "finished"):
                        status = "pending"
                    instructions.append(Instruction(id=inst_id, content=content, priority=priority, status=status))
                except (ValueError, IndexError):
                    if len(parts) == 1 and parts[0]:
                        instructions.append(Instruction(id=len(instructions) + 1, content=parts[0]))
                    continue
        return instructions

    @staticmethod
    def _parse_cot_instructions(raw_response: str) -> tuple[list[Instruction], str]:
        """Parse CoT response: reasoning text + delimited instruction block.

        Returns (instructions, reasoning_text).
        """
        start_marker = "<<<INSTRUCTIONS"
        end_marker = ">>>INSTRUCTIONS"

        start_idx = raw_response.find(start_marker)
        end_idx = raw_response.find(end_marker)

        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            reasoning = raw_response[:start_idx].strip()
            instruction_block = raw_response[start_idx + len(start_marker):end_idx].strip()
            instructions = InstructionTrackerEnvironment._parse_instructions(instruction_block)
            return instructions, reasoning

        # Fallback: no markers found, try parsing the full response
        instructions = InstructionTrackerEnvironment._parse_instructions(raw_response)
        return instructions, raw_response

    @staticmethod
    def _merge_instructions(prev: list[Instruction], new: list[Instruction]) -> list[Instruction]:
        """Merge new instructions with previous version.

        The LLM output should contain carried-forward instructions (with updated
        statuses/priorities) plus new ones. We trust the LLM's updates for IDs
        that appear in both lists, and carry over any old instructions the LLM
        omitted (preserving them unchanged).
        """
        if not prev:
            return new

        new_by_id = {inst.id: inst for inst in new}
        prev_by_id = {inst.id: inst for inst in prev}

        merged = []
        used_ids = set()

        # Start with all LLM-output instructions (trusted updates)
        for inst in new:
            merged.append(inst)
            used_ids.add(inst.id)

        # Carry over any previous instructions the LLM omitted
        next_id = max((i.id for i in merged), default=0) + 1
        for old in prev:
            if old.id not in used_ids:
                merged.append(Instruction(
                    id=old.id,
                    content=old.content,
                    priority=old.priority,
                    status=old.status,
                    created_version=old.created_version,
                    updated_version=old.updated_version,
                ))

        merged.sort(key=lambda i: i.id)
        return merged

    @staticmethod
    def _compute_changelog(prev: InstructionVersion | None, new_instructions: list[Instruction], new_version: int) -> str:
        if prev is None:
            ids = ", ".join(f"#{i.id}" for i in new_instructions)
            return f"init: {ids}" if ids else "init"

        prev_ids = {i.id for i in prev.instructions}
        new_ids = {i.id for i in new_instructions}

        added = new_ids - prev_ids
        removed = prev_ids - new_ids

        status_changes = []
        priority_changes = []
        for new_inst in new_instructions:
            for old_inst in prev.instructions:
                if new_inst.id == old_inst.id:
                    if new_inst.status != old_inst.status:
                        status_changes.append(f"#{new_inst.id} {old_inst.status}->{new_inst.status}")
                    if new_inst.priority != old_inst.priority:
                        priority_changes.append(f"#{new_inst.id} {old_inst.priority}->{new_inst.priority}")

        parts = []
        if added:
            parts.append(f"+#{', #'.join(str(i) for i in sorted(added))}")
        if removed:
            parts.append(f"-#{', #'.join(str(i) for i in sorted(removed))}")
        if status_changes:
            parts.append(", ".join(status_changes))
        if priority_changes:
            parts.append(", ".join(priority_changes))

        return "; ".join(parts) if parts else "no change"

    def _format_output(self, version: InstructionVersion) -> str:
        if not version.instructions:
            return f"## Instructions v{version.version} (empty)\n\nNo instructions yet."

        active = [i for i in version.instructions if i.status != "finished"]
        finished = [i for i in version.instructions if i.status == "finished"]

        lines = [f"## Active ({len(active)})\n"]
        for inst in active:
            lines.append(f"- [{inst.id}] {inst.content} [{inst.priority}] [{inst.status}]")

        # Show finished critical items as persistent reminders
        finished_critical = [i for i in finished if i.priority == "critical"]
        if finished_critical:
            lines.append(f"\n## Remember (completed but relevant context)")
            for inst in finished_critical:
                lines.append(f"- [{inst.id}] {inst.content}")

        return "\n".join(lines)

    def _make_output(self, output_text: str, *, returncode: int = 0, internal_log: list[dict] | None = None) -> dict[str, Any]:
        extra = {"visible": True}
        if internal_log:
            extra["internal_log"] = internal_log
        return {"output": output_text, "returncode": returncode, "exception_info": "", "extra": extra}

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

    def _inject_into_latest_user(self, messages: list[dict], summary: str) -> list[dict]:
        out = [dict(m) for m in messages]
        latest = self._latest_user_index_and_content(out)
        if latest is None:
            return messages
        idx, content = latest
        if self.config.injection_strategy == "replace":
            out[idx]["content"] = f"{self.config.get_auto_prompt_prefix()}{summary}"
        else:
            out[idx]["content"] = f"{content}\n\n{self.config.get_auto_prompt_prefix()}{summary}"
        return out
