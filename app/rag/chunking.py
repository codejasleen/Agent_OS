"""Token-aware recursive chunking.

Splits on the largest natural boundary that fits (sections, paragraphs,
sentences, then words), so chunks end at meaningful places instead of
mid-sentence. Overlap carries context across boundaries, which matters when the
answer to a question straddles two chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.rag.parsers import page_for_offset, strip_page_markers

DEFAULT_CHUNK_TOKENS = 512
DEFAULT_OVERLAP_TOKENS = 64

#: Tried in order; the first separator that produces pieces small enough wins.
SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    content: str
    ordinal: int
    token_count: int
    start_char: int
    metadata: dict[str, Any] = field(default_factory=dict)


@lru_cache(maxsize=1)
def _encoder() -> Any | None:
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # pragma: no cover - tiktoken optional at runtime
        return None


def count_tokens(text: str) -> int:
    """Token count, falling back to a word-based estimate if tiktoken is absent."""
    encoder = _encoder()
    if encoder is not None:
        return len(encoder.encode(text, disallowed_special=()))
    # ~0.75 words per token is the usual English rule of thumb.
    return max(1, int(len(text.split()) / 0.75))


def chunk_text(
    text: str,
    *,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    document_metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    if not text or not text.strip():
        return []
    if overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than chunk_tokens")

    pieces = _split_recursive(text, chunk_tokens)
    chunks: list[Chunk] = []
    buffer: list[str] = []
    buffer_tokens = 0
    ordinal = 0
    cursor = 0

    def flush(start_char: int) -> None:
        nonlocal buffer, buffer_tokens, ordinal
        if not buffer:
            return
        content = "".join(buffer).strip()
        if content:
            clean = strip_page_markers(content).strip()
            if clean:
                metadata = dict(document_metadata or {})
                page = page_for_offset(text, start_char)
                if page is not None:
                    metadata["page"] = page
                chunks.append(
                    Chunk(
                        content=clean,
                        ordinal=ordinal,
                        token_count=count_tokens(clean),
                        start_char=start_char,
                        metadata=metadata,
                    )
                )
                ordinal += 1
        buffer = []
        buffer_tokens = 0

    chunk_start = 0
    for piece in pieces:
        piece_tokens = count_tokens(piece)

        if buffer and buffer_tokens + piece_tokens > chunk_tokens:
            flush(chunk_start)
            # Carry the tail of the previous chunk forward as overlap.
            tail = _tail_by_tokens("".join(buffer), overlap_tokens)
            buffer = [tail] if tail else []
            buffer_tokens = count_tokens(tail) if tail else 0
            chunk_start = max(cursor - len(tail), 0)

        if not buffer:
            chunk_start = cursor
        buffer.append(piece)
        buffer_tokens += piece_tokens
        cursor += len(piece)

    flush(chunk_start)
    return chunks


def _split_recursive(text: str, limit: int) -> list[str]:
    """Break text into pieces no larger than `limit` tokens, keeping separators."""
    if count_tokens(text) <= limit:
        return [text]

    for separator in SEPARATORS:
        if separator not in text:
            continue
        parts = _split_keeping(text, separator)
        if len(parts) < 2:
            continue
        out: list[str] = []
        for part in parts:
            if count_tokens(part) > limit:
                out.extend(_split_recursive(part, limit))
            else:
                out.append(part)
        return out

    # No separator worked (e.g. one enormous token run): hard-split by characters.
    approx_chars = max(limit * 4, 200)
    return [text[i : i + approx_chars] for i in range(0, len(text), approx_chars)]


def _split_keeping(text: str, separator: str) -> list[str]:
    pattern = f"({re.escape(separator)})"
    tokens = re.split(pattern, text)
    parts: list[str] = []
    for index in range(0, len(tokens), 2):
        chunk = tokens[index]
        if index + 1 < len(tokens):
            chunk += tokens[index + 1]
        if chunk:
            parts.append(chunk)
    return parts


def _tail_by_tokens(text: str, tokens: int) -> str:
    if tokens <= 0 or not text:
        return ""
    encoder = _encoder()
    if encoder is not None:
        encoded = encoder.encode(text, disallowed_special=())
        return encoder.decode(encoded[-tokens:])
    words = text.split()
    return " ".join(words[-int(tokens * 0.75) :])
