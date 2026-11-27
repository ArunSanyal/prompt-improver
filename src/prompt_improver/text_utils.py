"""Parsing helpers for model replies."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:[a-zA-Z]+)?\s*\n?(.*?)```", re.DOTALL)


class JSONExtractionError(ValueError):
    """Raised when no JSON object can be parsed from a reply."""


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from a model reply.

    Accepts bare JSON, JSON inside a ```json (or plain ```) fence, and JSON surrounded by
    other text.
    """
    candidates = [m.group(1) for m in _FENCE_RE.finditer(text)]
    candidates.append(text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])

    for candidate in candidates:
        try:
            value = json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise JSONExtractionError(f"No JSON object found in reply: {text[:200]!r}")


def parse_score(value: Any) -> float:
    """Convert a score such as 87, "87", "87%" or "87/100" to a float in [0, 100]."""
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    if match is None:
        raise ValueError(f"Not a score: {value!r}")
    return max(0.0, min(100.0, float(match.group())))


def strip_code_fence(text: str) -> str:
    """Remove one wrapping code fence, if the whole reply is fenced."""
    stripped = text.strip()
    match = re.fullmatch(r"```[a-zA-Z]*\s*\n(.*?)\n?```", stripped, re.DOTALL)
    return match.group(1).strip() if match else stripped


def truncate(text: str, max_chars: int) -> str:
    """Cut ``text`` to ``max_chars`` characters, marking the cut."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n\n[... truncated, {len(text) - max_chars} more characters ...]"
