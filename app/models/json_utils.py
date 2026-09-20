"""Tolerant JSON extraction for LLM output.

Models emit JSON wrapped in prose, fenced in markdown, or with trailing commas.
Treating that as a hard failure wastes a round-trip; a small repair pass fixes
the overwhelming majority of cases deterministically.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


class JSONExtractionError(ValueError):
    pass


def extract_json(text: str) -> Any:
    """Parse the first valid JSON value in `text`.

    Tries, in order: the raw string, fenced code blocks, the first balanced
    object/array found by scanning, and finally a trailing-comma repair.
    """
    if not text or not text.strip():
        raise JSONExtractionError("empty response")

    for candidate in _candidates(text):
        for attempt in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue

    raise JSONExtractionError(f"no valid JSON found in response: {text[:300]!r}")


def _candidates(text: str) -> list[str]:
    stripped = text.strip()
    out = [stripped]
    out.extend(m.group(1).strip() for m in _FENCE_RE.finditer(text))
    out.extend(_balanced_spans(text))
    # Longest first: a full object beats a nested fragment of it.
    return sorted({c for c in out if c}, key=len, reverse=True)


def _balanced_spans(text: str) -> list[str]:
    """Find top-level balanced {...} / [...] spans, ignoring braces in strings."""
    spans: list[str] = []
    for opener, closer in (("{", "}"), ("[", "]")):
        depth = 0
        start = -1
        in_string = False
        escaped = False
        for i, ch in enumerate(text):
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == opener:
                if depth == 0:
                    start = i
                depth += 1
            elif ch == closer and depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    spans.append(text[start : i + 1])
                    start = -1
    return spans


def safe_dumps(value: Any, *, limit: int | None = None) -> str:
    """Serialize anything to JSON, falling back to `repr` for exotic objects."""
    try:
        out = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        out = repr(value)
    if limit is not None and len(out) > limit:
        return out[:limit] + f"... [truncated, {len(out)} chars total]"
    return out
