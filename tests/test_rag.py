"""RAG pipeline tests: parsing, chunking, embeddings and retrieval scoring."""

from __future__ import annotations

import json

import pytest

from app.models.embeddings import HashEmbeddings
from app.rag.chunking import chunk_text, count_tokens
from app.rag.parsers import (
    SUPPORTED_EXTENSIONS,
    ParseError,
    page_for_offset,
    parse_document,
    strip_page_markers,
)

# ---------------------------------------------------------------- parsing


def test_parses_text_markdown_csv_json(tmp_path):
    (tmp_path / "a.md").write_text("# Title\n\nSome body text.", encoding="utf-8")
    parsed = parse_document(tmp_path / "a.md")
    assert "Title" in parsed.text

    (tmp_path / "b.csv").write_text("name,role\nAda,eng\nGrace,adm\n", encoding="utf-8")
    parsed = parse_document(tmp_path / "b.csv")
    # Rows are rendered as self-describing records, not raw CSV.
    assert "name: Ada" in parsed.text
    assert parsed.metadata["rows"] == 2

    (tmp_path / "c.json").write_text(json.dumps({"k": [1, 2]}), encoding="utf-8")
    parsed = parse_document(tmp_path / "c.json")
    assert '"k"' in parsed.text


def test_unsupported_extension_is_rejected(tmp_path):
    (tmp_path / "a.exe").write_bytes(b"MZ")
    with pytest.raises(ParseError, match="unsupported file type"):
        parse_document(tmp_path / "a.exe")


def test_supported_extensions_cover_the_documented_set():
    for extension in (".pdf", ".txt", ".md", ".docx", ".html", ".csv", ".json"):
        assert extension in SUPPORTED_EXTENSIONS


def test_page_markers_map_offsets_and_are_stripped():
    text = "[[page:1]]\nalpha\n\n[[page:2]]\nbeta"
    assert page_for_offset(text, text.index("alpha")) == 1
    assert page_for_offset(text, text.index("beta")) == 2
    assert "[[page:" not in strip_page_markers(text)


# --------------------------------------------------------------- chunking


def test_chunks_respect_the_token_budget():
    text = "\n\n".join(f"Section {i}. " + "lorem ipsum " * 80 for i in range(12))
    chunks = chunk_text(text, chunk_tokens=200, overlap_tokens=20)

    assert len(chunks) > 1
    # Allow modest overshoot from the overlap carry, but nothing pathological.
    assert max(c.token_count for c in chunks) <= 320
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_chunks_carry_document_metadata():
    chunks = chunk_text(
        "alpha beta gamma. " * 200,
        chunk_tokens=64,
        overlap_tokens=8,
        document_metadata={"source": "doc.pdf"},
    )
    assert chunks
    assert all(c.metadata["source"] == "doc.pdf" for c in chunks)


def test_overlap_must_be_smaller_than_the_chunk():
    with pytest.raises(ValueError):
        chunk_text("text", chunk_tokens=10, overlap_tokens=10)


def test_empty_input_yields_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_token_counting_is_monotonic():
    assert count_tokens("word") < count_tokens("word " * 50)


def test_very_long_unbroken_text_is_still_chunked():
    """No separator to split on must not produce one enormous chunk."""
    chunks = chunk_text("x" * 20000, chunk_tokens=100, overlap_tokens=10)
    assert len(chunks) > 1


# ------------------------------------------------------------- embeddings


@pytest.mark.asyncio
async def test_hash_embeddings_are_deterministic_and_normalised():
    client = HashEmbeddings(model="hash", dim=128)
    first = await client.embed(["the quick brown fox"])
    second = await client.embed(["the quick brown fox"])

    assert first == second
    assert len(first[0]) == 128
    magnitude = sum(v * v for v in first[0]) ** 0.5
    assert magnitude == pytest.approx(1.0, abs=1e-6)


@pytest.mark.asyncio
async def test_hash_embeddings_capture_lexical_similarity():
    """The offline fallback must be weak but not meaningless."""
    client = HashEmbeddings(model="hash", dim=512)
    vectors = await client.embed(
        [
            "annual revenue growth and profit margins",
            "revenue growth and margins for the year",
            "the cat sat on the mat",
        ]
    )

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    related = dot(vectors[0], vectors[1])
    unrelated = dot(vectors[0], vectors[2])
    assert related > unrelated


@pytest.mark.asyncio
async def test_empty_batch_returns_empty():
    client = HashEmbeddings(model="hash", dim=64)
    assert await client.embed([]) == []


# ------------------------------------------------- retrieval metric scoring


def test_retrieval_metrics_reward_hits_and_punish_misses():
    from app.evaluation.metrics import score_retrieval
    from app.evaluation.schema import EvalCase, RetrievalExpectation

    case = EvalCase(
        id="r",
        goal="g",
        retrieval=RetrievalExpectation(relevant=["strategy-2026.pdf"], k=3),
    )

    perfect = score_retrieval(case, [], ["strategy-2026.pdf"])
    assert perfect["recall_at_k"] == 1.0
    assert perfect["precision_at_k"] == 1.0

    diluted = score_retrieval(case, [], ["strategy-2026.pdf", "other.md", "more.md"])
    assert diluted["recall_at_k"] == 1.0
    # Reported metrics are rounded to 4 dp for stable report output.
    assert diluted["precision_at_k"] == pytest.approx(1 / 3, abs=1e-4)

    missed = score_retrieval(case, [], ["unrelated.md"])
    assert missed["recall_at_k"] == 0.0

    never_ran = score_retrieval(case, [], [])
    assert never_ran["recall_at_k"] == 0.0
    assert "never performed" in never_ran["note"]


def test_retrieval_metric_is_none_when_not_applicable():
    from app.evaluation.metrics import score_retrieval
    from app.evaluation.schema import EvalCase

    # No ground truth declared -> not measured, rather than scored zero.
    assert score_retrieval(EvalCase(id="x", goal="g"), [], ["a.pdf"]) is None
