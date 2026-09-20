"""Document parsing.

Each parser returns plain text plus per-document metadata. Page numbers are
preserved for PDFs as inline markers so a retrieved chunk can cite its page -
groundedness is only checkable if a citation points somewhere specific.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {
    ".pdf", ".txt", ".md", ".markdown", ".docx", ".html", ".htm", ".csv", ".json",
}

PAGE_MARKER = "\n\n[[page:{n}]]\n\n"
_PAGE_MARKER_RE = re.compile(r"\[\[page:(\d+)\]\]")


class ParseError(Exception):
    pass


@dataclass
class ParsedDocument:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.text)


def parse_document(path: Path, *, mime_type: str | None = None) -> ParsedDocument:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ParseError(
            f"unsupported file type '{suffix}'. Supported: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix == ".docx":
        return _parse_docx(path)
    if suffix in (".html", ".htm"):
        return _parse_html(path)
    if suffix == ".csv":
        return _parse_csv(path)
    if suffix == ".json":
        return _parse_json(path)
    return _parse_text(path)


def page_for_offset(text: str, offset: int) -> int | None:
    """Which page a character offset falls on, using the inline markers."""
    page = None
    for match in _PAGE_MARKER_RE.finditer(text):
        if match.start() > offset:
            break
        page = int(match.group(1))
    return page


def strip_page_markers(text: str) -> str:
    return _PAGE_MARKER_RE.sub("", text)


# ------------------------------------------------------------------ impls


def _parse_pdf(path: Path) -> ParsedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ParseError("pypdf is required to parse PDFs") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ParseError(f"could not open PDF: {exc}") from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ParseError("PDF is password protected") from exc

    chunks: list[str] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            content = page.extract_text() or ""
        except Exception:
            content = ""
        chunks.append(PAGE_MARKER.format(n=index) + content)

    text = _normalize("".join(chunks))
    if not text.strip():
        raise ParseError(
            "no extractable text found - this looks like a scanned PDF. "
            "OCR is not enabled."
        )

    info = reader.metadata or {}
    return ParsedDocument(
        text=text,
        metadata={
            "pages": len(reader.pages),
            "title": str(info.get("/Title", "") or ""),
            "author": str(info.get("/Author", "") or ""),
            "format": "pdf",
        },
    )


def _parse_docx(path: Path) -> ParsedDocument:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover
        raise ParseError("python-docx is required to parse .docx files") from exc

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise ParseError(f"could not open DOCX: {exc}") from exc

    blocks = [p.text for p in document.paragraphs if p.text.strip()]

    # Tables carry a lot of the signal in business documents; flatten them.
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                blocks.append(" | ".join(cells))

    return ParsedDocument(
        text=_normalize("\n\n".join(blocks)),
        metadata={
            "format": "docx",
            "paragraphs": len(document.paragraphs),
            "tables": len(document.tables),
        },
    )


def _parse_html(path: Path) -> ParsedDocument:
    from bs4 import BeautifulSoup

    markup = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(markup, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    return ParsedDocument(
        text=_normalize(soup.get_text("\n", strip=True)),
        metadata={"format": "html", "title": title},
    )


def _parse_csv(path: Path) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8", errors="replace")
    reader = csv.reader(io.StringIO(raw))
    rows = list(reader)
    if not rows:
        raise ParseError("CSV file is empty")

    header, *body = rows
    # Render as "column: value" records - far more retrievable than raw CSV,
    # because each row becomes a self-describing passage.
    lines: list[str] = []
    for index, row in enumerate(body, start=1):
        pairs = [
            f"{col}: {val}"
            for col, val in zip(header, row, strict=False)
            if str(val).strip()
        ]
        if pairs:
            lines.append(f"Row {index} - " + "; ".join(pairs))

    return ParsedDocument(
        text=_normalize("\n".join(lines)),
        metadata={"format": "csv", "rows": len(body), "columns": header},
    )


def _parse_json(path: Path) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ParseError(f"invalid JSON: {exc}") from exc
    return ParsedDocument(
        text=_normalize(json.dumps(data, indent=2, ensure_ascii=False)),
        metadata={"format": "json", "top_level_type": type(data).__name__},
    )


def _parse_text(path: Path) -> ParsedDocument:
    text = path.read_text(encoding="utf-8", errors="replace")
    return ParsedDocument(
        text=_normalize(text),
        metadata={"format": path.suffix.lstrip(".") or "txt", "lines": text.count("\n") + 1},
    )


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
