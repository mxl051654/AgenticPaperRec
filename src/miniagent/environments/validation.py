import json
import re
from typing import Any

from pydantic import BaseModel


class ValidationEnvironmentConfig(BaseModel):
    pass


def _check_length(args: dict) -> dict:
    """Check if text meets length constraints."""
    text = args.get("text", "")
    mode = args.get("mode", "char")
    min_len = args.get("min")
    max_len = args.get("max")

    if mode == "word":
        actual = len(text.split())
    elif mode == "sentence":
        actual = len(re.split(r'[.!?]+', text))
    elif mode == "paragraph":
        actual = len([p for p in text.split("\n\n") if p.strip()])
    else:  # char
        actual = len(text)

    result = {"pass": True, "actual": actual, "mode": mode, "detail": ""}
    if min_len is not None and actual < min_len:
        result["pass"] = False
        result["detail"] = f"Length {actual} is below minimum {min_len} ({mode})"
    if max_len is not None and actual > max_len:
        result["pass"] = False
        result["detail"] = f"Length {actual} exceeds maximum {max_len} ({mode})"
    if result["pass"]:
        result["detail"] = f"Length {actual} is within range ({mode})"
    return result


def _check_keywords(args: dict) -> dict:
    """Check keyword constraints."""
    text = args.get("text", "").lower()
    keywords = [k.lower() for k in args.get("keywords", [])]
    mode = args.get("mode", "must_include")

    found = [kw for kw in keywords if kw in text]
    missing = [kw for kw in keywords if kw not in text]

    if mode == "must_include":
        passed = len(missing) == 0
        detail = f"Found: {found}, Missing: {missing}" if missing else f"All keywords found: {found}"
    else:  # must_not_include
        passed = len(found) == 0
        detail = f"Forbidden keywords found: {found}" if found else "No forbidden keywords found"

    return {"pass": passed, "found": found, "missing": missing, "detail": detail}


def _check_format(args: dict) -> dict:
    """Check if text matches a structured format."""
    text = args.get("text", "").strip()
    format_type = args.get("format_type", "json")

    if format_type == "json":
        try:
            json.loads(text)
            return {"pass": True, "detail": "Valid JSON"}
        except json.JSONDecodeError as e:
            return {"pass": False, "detail": f"Invalid JSON: {e}"}

    if format_type == "xml":
        import xml.etree.ElementTree as ET
        try:
            ET.fromstring(text)
            return {"pass": True, "detail": "Valid XML"}
        except ET.ParseError as e:
            return {"pass": False, "detail": f"Invalid XML: {e}"}

    if format_type == "csv":
        lines = text.split("\n")
        if len(lines) < 1:
            return {"pass": False, "detail": "Empty CSV"}
        return {"pass": True, "detail": f"CSV with {len(lines)} lines"}

    if format_type == "markdown":
        # Basic markdown validation: check for common structural issues
        return {"pass": True, "detail": "Markdown format accepted"}

    return {"pass": False, "detail": f"Unknown format type: {format_type}"}


def _echo_tool(args: dict) -> dict:
    """Simply echo back the tool arguments.

    For tools like `itracker` that just need their arguments
    echoed back as the tool result (no actual processing required).
    """
    return args


class ValidationEnvironment:
    """Environment that executes constraint-checking tools for instruction following tasks."""

    _CHECKERS = {
        "check_length": _check_length,
        "check_keywords": _check_keywords,
        "check_format": _check_format,
        # Generic echo: any tool not in _CHECKERS but in _ECHO_TOOLS
        # will have its args echoed back as JSON
    }

    _ECHO_TOOLS = {
        "itracker",
    }

    def __init__(self, *, config_class: type = ValidationEnvironmentConfig, **kwargs):
        self.config = config_class(**kwargs)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        tool_name = action.get("tool", "bash")
        # Backward compat: if no tool field, treat as bash
        if tool_name == "bash":
            command = action.get("command", "")
            return {"output": command, "returncode": 0, "exception_info": ""}

        checker = self._CHECKERS.get(tool_name)
        if checker is not None:
            args = action.get("args", {})
            try:
                result = checker(args)
            except Exception as e:
                return {
                    "output": json.dumps({"pass": False, "detail": str(e)}),
                    "returncode": 1,
                    "exception_info": str(e),
                }
            returncode = 0 if result["pass"] else 1
            return {"output": json.dumps(result), "returncode": returncode, "exception_info": ""}

        if tool_name in self._ECHO_TOOLS:
            # Echo tool args back as result for tools that don't need processing
            args = action.get("args", {})
            return {"output": json.dumps(args), "returncode": 0, "exception_info": ""}

        return {
            "output": json.dumps({"pass": False, "detail": f"Unknown tool: {tool_name}"}),
            "returncode": 1,
            "exception_info": f"Unknown validation tool: {tool_name}",
        }

        args = action.get("args", {})
        try:
            result = checker(args)
        except Exception as e:
            return {
                "output": json.dumps({"pass": False, "detail": str(e)}),
                "returncode": 1,
                "exception_info": str(e),
            }

        returncode = 0 if result["pass"] else 1
        return {"output": json.dumps(result), "returncode": returncode, "exception_info": ""}

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return {}

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }
