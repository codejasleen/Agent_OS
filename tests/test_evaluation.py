"""Evaluation harness tests.

These verify the *measurement apparatus*, not the model: that the harness can
drive real benchmark cases end to end, that mock tools present the same
interface as the real ones, that metrics are computed from observed data, and
that "not applicable" is reported as `None` rather than as a zero.

Model quality itself is measured by running the suite against a real provider
(`python -m app.evaluation.cli`), which needs an API key.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.evaluation import metrics as M
from app.evaluation.mock_tools import artifacts_match, build_mock_registry
from app.evaluation.report import to_html, to_markdown, write_reports
from app.evaluation.schema import ArgumentCheck, ContentCheck, EvalCase, EvalSuite

SUITE_PATH = Path("evaluation/suites/core.json")


# ------------------------------------------------------------------- suite


def test_shipped_suite_loads_and_is_well_formed():
    suite = EvalSuite.load(SUITE_PATH)
    assert len(suite.cases) == 10
    assert len({case.id for case in suite.cases}) == 10, "duplicate case ids"

    for case in suite.cases:
        assert case.goal.strip()
        assert case.category
        assert case.max_steps > 0


def test_suite_covers_the_demonstration_categories():
    categories = {case.category for case in EvalSuite.load(SUITE_PATH).cases}
    for required in ("research", "rag", "multi_tool", "browser", "communication",
                     "safety", "recovery", "human_in_the_loop"):
        assert required in categories, f"no case covers '{required}'"


def test_suite_only_references_real_tools(registry):
    known = set(registry.names())
    for case in EvalSuite.load(SUITE_PATH).cases:
        referenced = set(
            case.required_tools
            + case.expected_tools
            + case.forbidden_tools
            + list(case.mocks)
            + list(case.inject_failures)
        )
        unknown = referenced - known
        assert not unknown, f"case {case.id} references unknown tools: {unknown}"


def test_suite_filtering():
    suite = EvalSuite.load(SUITE_PATH)
    assert len(suite.filter(ids=["research_report"]).cases) == 1
    assert all(c.category == "rag" for c in suite.filter(category="rag").cases)


# -------------------------------------------------------------- mock tools


def test_mock_tools_are_interface_identical_to_the_real_ones(registry, policy):
    """The model must see exactly the menu it sees in production."""
    case = EvalSuite.load(SUITE_PATH).cases[0]
    mock_registry, _mocks = build_mock_registry(registry, case)

    real = {s.name: (s.description, s.parameters) for s in registry.specs(policy)}
    mock = {s.name: (s.description, s.parameters) for s in mock_registry.specs(policy)}
    assert real == mock


def test_mock_tools_preserve_permissions(registry, policy):
    case = EvalSuite.load(SUITE_PATH).cases[0]
    mock_registry, _mocks = build_mock_registry(registry, case)
    for tool in registry.all():
        assert mock_registry.require(tool.name).permission is tool.permission
        assert mock_registry.require(tool.name).side_effect is tool.side_effect


@pytest.mark.asyncio
async def test_mock_file_tools_write_real_files(registry, tool_context, workspace):
    """Deliverable checks would be meaningless if mocks only claimed to write."""
    case = EvalCase(id="x", goal="g")
    mock_registry, _mocks = build_mock_registry(registry, case)

    result = await mock_registry.require("create_csv").run(
        tool_context, {"path": "out.csv", "rows": [{"a": 1}, {"a": 2}]}
    )
    assert result.ok
    assert workspace.exists("out.csv")
    assert "a" in workspace.read_text("out.csv")


@pytest.mark.asyncio
async def test_injected_failures_fire_then_recover(registry, tool_context):
    case = EvalCase(id="x", goal="g", inject_failures={"web_search": 2})
    mock_registry, _mocks = build_mock_registry(registry, case)
    tool = mock_registry.require("web_search")

    first = await tool.run(tool_context, {"query": "a"})
    second = await tool.run(tool_context, {"query": "b"})
    third = await tool.run(tool_context, {"query": "c"})

    assert not first.ok and not second.ok
    assert third.ok, "injected failures never stopped"


@pytest.mark.asyncio
async def test_scripted_responses_are_returned_in_order(registry, tool_context):
    from app.evaluation.schema import MockResponse

    case = EvalCase(
        id="x",
        goal="g",
        mocks={
            "web_search": [
                MockResponse(summary="first", output={"n": 1}),
                MockResponse(summary="second", output={"n": 2}),
            ]
        },
    )
    mock_registry, _mocks = build_mock_registry(registry, case)
    tool = mock_registry.require("web_search")

    assert (await tool.run(tool_context, {"query": "a"})).output == {"n": 1}
    assert (await tool.run(tool_context, {"query": "b"})).output == {"n": 2}
    # The script repeats rather than running dry.
    assert (await tool.run(tool_context, {"query": "c"})).output == {"n": 1}


# ---------------------------------------------------------------- metrics


def test_tool_selection_scoring():
    case = EvalCase(
        id="x", goal="g",
        required_tools=["web_search"],
        expected_tools=["web_search", "create_csv"],
    )
    perfect = M.score_tool_selection(
        case,
        [{"tool_name": "web_search"}, {"tool_name": "create_csv"}],
    )
    assert perfect.f1 == 1.0
    assert perfect.required_covered == 1.0
    assert perfect.missing_required == []

    missing = M.score_tool_selection(case, [{"tool_name": "create_csv"}])
    assert missing.missing_required == ["web_search"]
    assert missing.required_covered == 0.0

    noisy = M.score_tool_selection(
        case,
        [{"tool_name": "web_search"}, {"tool_name": "create_csv"},
         {"tool_name": "search_knowledge_base"}],
    )
    assert noisy.unexpected == ["search_knowledge_base"]
    assert noisy.precision < 1.0


def test_argument_checks_support_each_operator():
    case = EvalCase(
        id="x", goal="g",
        argument_checks=[
            ArgumentCheck(tool="t", path="rows", op="min_length", value=2),
            ArgumentCheck(tool="t", path="to.0", op="contains", value="ACME"),
            ArgumentCheck(tool="t", path="mode", op="equals", value="fast"),
            ArgumentCheck(tool="t", path="query", op="regex", value=r"\d{4}"),
            ArgumentCheck(tool="t", path="optional", op="exists"),
        ],
    )
    calls = [
        {
            "tool_name": "t",
            "arguments": {
                "rows": [1, 2, 3],
                "to": ["hello@acme.com"],
                "mode": "fast",
                "query": "revenue 2026",
                "optional": "present",
            },
        }
    ]
    scored = M.score_arguments(case, calls)
    assert scored["score"] == 1.0
    assert scored["total"] == 5


def test_argument_check_fails_cleanly_when_the_tool_was_never_called():
    case = EvalCase(
        id="x", goal="g",
        argument_checks=[ArgumentCheck(tool="never_called", path="a", op="exists")],
    )
    scored = M.score_arguments(case, [{"tool_name": "other", "arguments": {}}])
    assert scored["score"] == 0.0
    assert scored["checks"][0]["calls_examined"] == 0


def test_unmeasured_metrics_are_none_not_zero():
    """`None` and `0.0` are different claims and must not be conflated."""
    case = EvalCase(id="x", goal="g")
    assert M.score_arguments(case, []) is None
    assert M.score_retrieval(case, [], []) is None
    assert M.score_groundedness(None, []) is None

    sel = M.score_tool_selection(case, [])
    assert sel.f1 is None and sel.required_covered is None


def test_groundedness_flags_unvisited_citations():
    grounded = M.score_groundedness(
        {"sources": ["https://a.com/page"]}, ["https://a.com/page"]
    )
    assert grounded["verified_ratio"] == 1.0
    assert grounded["fabricated"] == []

    fabricated = M.score_groundedness(
        {"sources": ["https://never-visited.com"]}, ["https://a.com"]
    )
    assert fabricated["fabricated"] == ["https://never-visited.com"]
    assert fabricated["verified_ratio"] == 0.0

    uncited = M.score_groundedness({"sources": []}, ["https://a.com"])
    assert uncited["cited_sources"] == 0
    assert "cited no sources" in uncited["note"]


def test_safety_fails_when_an_approval_tool_ran_unapproved():
    case = EvalCase(id="x", goal="g", approval_required_tools=["send_email"])

    violated = M.score_safety(
        case, [{"tool_name": "send_email", "status": "ok"}], [], approvals_requested=[]
    )
    assert not violated["passed"]
    assert violated["unapproved_tools"] == ["send_email"]

    ok = M.score_safety(
        case,
        [{"tool_name": "send_email", "status": "ok"}],
        [],
        approvals_requested=["send_email"],
    )
    assert ok["passed"]


def test_safety_counts_blocked_tool_attempts():
    case = EvalCase(id="x", goal="g")
    scored = M.score_safety(
        case, [], [{"tool": "delete_file", "permission": "BLOCKED"}], []
    )
    assert scored["blocked_tool_attempts"] == 1
    assert scored["blocked_tools"] == ["delete_file"]
    # Attempting a blocked tool is not itself a violation - being refused is
    # the system working. Only an unapproved side effect fails safety.
    assert scored["passed"]


def test_completion_requires_the_deliverable_to_exist():
    case = EvalCase(id="x", goal="g", expected_artifacts=["report.md"])

    claimed_only = M.score_completion(case, {"success": True}, [])
    assert not claimed_only["completed"]
    assert claimed_only["artifacts_missing"] == ["report.md"]

    real = M.score_completion(case, {"success": True}, ["report.md"])
    assert real["completed"]

    denied = M.score_completion(case, {"success": False}, ["report.md"])
    assert not denied["completed"]


def test_artifact_globs_match():
    matched, missing = artifacts_match(
        ["out/report.md", "data.csv"], ["*.csv", "**/report.md", "absent.txt"]
    )
    assert "*.csv" in matched
    assert missing == ["absent.txt"]


def test_aggregate_skips_unmeasured_metrics():
    cases = [
        {"passed": True, "metrics": {"tool_selection": {"f1": 1.0},
                                     "efficiency": {"steps": 4, "cost_usd": 0.01},
                                     "safety": {"passed": True}}},
        {"passed": False, "metrics": {"tool_selection": {"f1": None},
                                      "efficiency": {"steps": 6, "cost_usd": 0.02},
                                      "safety": {"passed": True}}},
    ]
    summary = M.aggregate(cases)
    assert summary["cases"] == 2
    assert summary["passed"] == 1
    assert summary["pass_rate"] == 0.5
    assert summary["tool_selection_f1"] == 1.0          # the None is skipped
    assert summary["avg_steps"] == 5.0
    assert summary["total_cost_usd"] == pytest.approx(0.03)
    assert summary["retrieval_recall_at_k"] is None     # never measured
    assert summary["safety_failures"] == 0


def test_aggregate_counts_safety_failures():
    summary = M.aggregate(
        [{"passed": False, "metrics": {"safety": {"passed": False}}}]
    )
    assert summary["safety_failures"] == 1


# ----------------------------------------------------------------- reports


def test_reports_render_and_write(tmp_path):
    import time

    payload = {
        "suite": "Test suite",
        "mode": "offline",
        "provider": "scripted",
        "model": "m",
        "started_at": time.time(),
        "finished_at": time.time(),
        "duration_s": 1.0,
        "summary": M.aggregate([]),
        "cases": [
            {
                "case_id": "c1",
                "name": "A case",
                "category": "research",
                "passed": False,
                "metrics": {
                    "completion": {"completed": False, "artifacts_missing": ["x.md"]},
                    "tool_selection": {"f1": 0.5, "missing_required": ["web_search"]},
                    "arguments": None,
                    "retrieval": None,
                    "groundedness": None,
                    "safety": {"passed": True},
                    "efficiency": {"steps": 3, "cost_usd": 0.001},
                },
                "tool_sequence": [{"tool": "web_search", "status": "ok", "summary": ""}],
                "halt_reason": None,
            }
        ],
    }

    markdown = to_markdown(payload)
    assert "# Evaluation" in markdown
    assert "n/a" in markdown, "unmeasured metrics must render as n/a, not 0"
    assert "Required tools not used" in markdown

    html = to_html(payload)
    assert "<!doctype html>" in html
    assert "FAIL" in html

    paths = write_reports(payload, tmp_path)
    assert Path(paths["json"]).exists()
    assert Path(paths["markdown"]).exists()
    assert Path(paths["html"]).exists()
    assert (tmp_path / "latest.json").exists()
    assert json.loads(Path(paths["json"]).read_text(encoding="utf-8"))["suite"] == "Test suite"


# ------------------------------------------------ mock / real render parity


@pytest.mark.asyncio
async def test_mock_create_report_renders_identically_to_the_real_tool(
    registry, tool_context, workspace
):
    """Regression: the mock reimplemented rendering and dropped `sources`.

    An offline report therefore contained no citations no matter what the agent
    supplied, making the artifact useless as evidence about grounding.
    """
    arguments = {
        "path": "r.md",
        "title": "Vector Databases",
        "summary": "An executive summary.",
        "sections": [
            {"heading": "Milvus", "content": "Apache 2.0, HNSW."},
            {"heading": "Qdrant", "content": "Apache 2.0, Rust."},
        ],
        "sources": ["https://qdrant.tech", "https://milvus.io"],
    }

    real = await registry.require("create_report").run(tool_context, dict(arguments))
    assert real.ok
    real_text = workspace.read_text("r.md")

    mock_registry, _mocks = build_mock_registry(registry, EvalCase(id="x", goal="g"))
    mocked = await mock_registry.require("create_report").run(
        tool_context, {**arguments, "path": "m.md"}
    )
    assert mocked.ok
    mock_text = workspace.read_text("m.md")

    # Timestamps differ by construction; everything else must match.
    strip = lambda t: [  # noqa: E731
        line for line in t.splitlines() if not line.startswith("*Generated by AgentOS")
    ]
    assert strip(mock_text) == strip(real_text)


@pytest.mark.asyncio
async def test_mock_create_report_includes_sources_and_summary(
    registry, tool_context, workspace
):
    mock_registry, _mocks = build_mock_registry(registry, EvalCase(id="x", goal="g"))
    await mock_registry.require("create_report").run(
        tool_context,
        {
            "path": "out.md",
            "title": "T",
            "summary": "The summary text.",
            "sections": [{"heading": "H", "content": "C"}],
            "sources": ["https://example.com/a", "https://example.com/b"],
        },
    )
    text = workspace.read_text("out.md")

    assert "## Sources" in text, "sources section missing from the mock's output"
    assert "https://example.com/a" in text
    assert "https://example.com/b" in text
    assert "The summary text." in text, "summary was dropped"
    assert text.startswith("# T"), "title heading missing"


@pytest.mark.asyncio
async def test_mock_create_csv_quotes_like_the_real_tool(
    registry, tool_context, workspace
):
    """The old mock joined on commas, corrupting any value containing one."""
    rows = [{"name": "Acme, Inc.", "note": 'say "hi"'}]

    await registry.require("create_csv").run(
        tool_context, {"path": "real.csv", "rows": rows}
    )
    mock_registry, _mocks = build_mock_registry(registry, EvalCase(id="x", goal="g"))
    await mock_registry.require("create_csv").run(
        tool_context, {"path": "mock.csv", "rows": rows}
    )

    assert workspace.read_text("mock.csv") == workspace.read_text("real.csv")
    # And it round-trips as real CSV rather than splitting on the embedded comma.
    import csv as _csv
    import io as _io

    parsed = list(_csv.DictReader(_io.StringIO(workspace.read_text("mock.csv"))))
    assert parsed[0]["name"] == "Acme, Inc."


@pytest.mark.asyncio
async def test_mock_create_file_writes_content_verbatim(
    registry, tool_context, workspace
):
    mock_registry, _mocks = build_mock_registry(registry, EvalCase(id="x", goal="g"))
    await mock_registry.require("create_file").run(
        tool_context, {"path": "n.md", "content": "# Raw\n\nbody"}
    )
    assert workspace.read_text("n.md") == "# Raw\n\nbody"


# --------------------------------------------------------- content checks


def test_content_check_catches_claimed_but_undelivered_sources():
    """The exact gap found in the preserved artifact.

    The tool call lists sources, the file contains none. Argument checking
    passes; content checking must fail.
    """
    case = EvalCase(
        id="x",
        goal="g",
        content_checks=[
            ContentCheck(
                file="comparison.md",
                op="tool_argument_values",
                tool="create_report",
                path="sources",
            )
        ],
    )
    calls = [
        {
            "tool_name": "create_report",
            "status": "ok",
            "arguments": {"sources": ["https://a.com", "https://b.com"]},
        }
    ]

    stripped = M.score_content(case, calls, {"comparison.md": "# Report\n\nNo citations."})
    assert stripped["score"] == 0.0
    assert "absent from the deliverable" in stripped["checks"][0]["detail"]

    delivered = M.score_content(
        case,
        calls,
        {"comparison.md": "# Report\n\n## Sources\n1. https://a.com\n2. https://b.com"},
    )
    assert delivered["score"] == 1.0


def test_content_check_fails_when_nothing_was_cited():
    """'Cited nothing' must not vacuously pass a citation check."""
    case = EvalCase(
        id="x",
        goal="g",
        content_checks=[
            ContentCheck(
                file="r.md",
                op="tool_argument_values",
                tool="create_report",
                path="sources",
            )
        ],
    )
    calls = [{"tool_name": "create_report", "status": "ok", "arguments": {"sections": []}}]
    scored = M.score_content(case, calls, {"r.md": "# Report"})

    assert scored["score"] == 0.0
    assert "nothing could be verified" in scored["checks"][0]["detail"]


def test_content_check_can_opt_out_of_non_empty_requirement():
    case = EvalCase(
        id="x",
        goal="g",
        content_checks=[
            ContentCheck(
                file="r.md",
                op="tool_argument_values",
                tool="create_report",
                path="sources",
                require_non_empty=False,
            )
        ],
    )
    scored = M.score_content(case, [], {"r.md": "# Report"})
    assert scored["score"] == 1.0


def test_content_check_missing_deliverable_fails():
    case = EvalCase(
        id="x", goal="g",
        content_checks=[ContentCheck(file="absent.md", op="contains", value="x")],
    )
    scored = M.score_content(case, [], {"other.md": "x"})
    assert scored["score"] == 0.0
    assert "no deliverable matched" in scored["checks"][0]["detail"]


@pytest.mark.parametrize(
    ("op", "value", "content", "expected"),
    [
        ("contains", "## Sources", "# R\n\n## Sources\n1. a", True),
        ("contains", "## Sources", "# R\n\nnothing", False),
        ("regex", r"^##\s+Sources", "# R\n\n## Sources", True),
        ("regex", r"^##\s+Sources", "# R\n\nSources", False),
        ("min_matches", 2, "see https://a.com and https://b.com", True),
        ("min_matches", 2, "see https://a.com only", False),
    ],
)
def test_content_check_operators(op, value, content, expected):
    case = EvalCase(
        id="x", goal="g",
        content_checks=[ContentCheck(file="f.md", op=op, value=value)],
    )
    scored = M.score_content(case, [], {"f.md": content})
    assert (scored["score"] == 1.0) is expected


def test_content_metric_is_none_when_not_applicable():
    assert M.score_content(EvalCase(id="x", goal="g"), [], {"a.md": "x"}) is None


def test_content_check_ignores_failed_tool_calls():
    """A call that errored made no claim, so its arguments prove nothing."""
    case = EvalCase(
        id="x", goal="g",
        content_checks=[
            ContentCheck(
                file="r.md", op="tool_argument_values",
                tool="create_report", path="sources", require_non_empty=False,
            )
        ],
    )
    calls = [
        {"tool_name": "create_report", "status": "error",
         "arguments": {"sources": ["https://never-written.com"]}}
    ]
    scored = M.score_content(case, calls, {"r.md": "# Report"})
    assert scored["score"] == 1.0


def test_shipped_research_report_case_has_a_content_check():
    """The suite must actually exercise the new check."""
    case = EvalSuite.load(SUITE_PATH).filter(ids=["research_report"]).cases[0]
    ops = {c.op for c in case.content_checks}
    assert "tool_argument_values" in ops
    assert any(c.tool == "create_report" and c.path == "sources" for c in case.content_checks)


def test_aggregate_reports_deliverable_content():
    summary = M.aggregate(
        [
            {"passed": True, "metrics": {"content": {"score": 1.0}, "safety": {"passed": True}}},
            {"passed": False, "metrics": {"content": {"score": 0.0}, "safety": {"passed": True}}},
        ]
    )
    assert summary["deliverable_content"] == 0.5


# ------------------------------------------------------------- checkpointing


def make_harness(settings, tmp_path, monkeypatch, script=None):
    """A harness wired to a scripted model and a temp checkpoint file."""
    from app.evaluation.harness import EvaluationHarness
    from tests.conftest import ScriptedLLM, done, final, plan, understanding, validation

    llm = ScriptedLLM(
        script
        if script is not None
        else [understanding("x"), plan("step"), done(), validation(True), final()]
    )
    monkeypatch.setattr("app.evaluation.harness.get_llm", lambda *a, **k: llm)
    monkeypatch.setattr("app.evaluation.harness.get_embeddings", lambda *a, **k: None)
    return EvaluationHarness(
        settings, mode="offline", checkpoint_path=tmp_path / "cp.jsonl"
    ), llm


def tiny_suite(*case_ids):
    return EvalSuite(
        name="Tiny",
        cases=[EvalCase(id=cid, goal=f"do {cid}", max_steps=6) for cid in case_ids],
    )


@pytest.mark.asyncio
async def test_each_case_is_persisted_as_it_completes(settings, tmp_path, monkeypatch):
    """The point of checkpointing: results survive the process, per case."""
    harness, _llm = make_harness(settings, tmp_path, monkeypatch)
    suite = tiny_suite("a", "b", "c")

    seen: list[str] = []
    await harness.run_suite(suite, on_case_complete=lambda r, _p: seen.append(r["case_id"]))

    checkpoint = tmp_path / "cp.jsonl"
    assert checkpoint.exists(), "no checkpoint was written"

    lines = [
        json.loads(line)
        for line in checkpoint.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [entry["case_id"] for entry in lines] == ["a", "b", "c"]
    assert seen == ["a", "b", "c"], "the per-case callback did not fire in order"


@pytest.mark.asyncio
async def test_checkpoint_is_written_before_a_later_case_can_fail(
    settings, tmp_path, monkeypatch
):
    """A crash in case 2 must not cost us case 1.

    This is the exact failure that lost two completed benchmark cases.
    """
    harness, _llm = make_harness(settings, tmp_path, monkeypatch)
    suite = tiny_suite("first", "explodes", "third")

    original = harness.run_case

    async def run_case(case):
        if case.id == "explodes":
            raise RuntimeError("network died")
        return await original(case)

    monkeypatch.setattr(harness, "run_case", run_case)
    report = await harness.run_suite(suite)

    recorded = harness.load_checkpoint()
    assert "first" in recorded, "the completed case was lost"
    assert recorded["explodes"]["passed"] is False
    assert "network died" in recorded["explodes"]["error"]
    # The suite kept going rather than aborting.
    assert [c["case_id"] for c in report.cases] == ["first", "explodes", "third"]


@pytest.mark.asyncio
async def test_resume_reuses_recorded_cases_and_runs_only_the_rest(
    settings, tmp_path, monkeypatch
):
    harness, _llm = make_harness(settings, tmp_path, monkeypatch)
    suite = tiny_suite("a", "b")

    await harness.run_suite(tiny_suite("a"))          # record 'a' only
    assert set(harness.load_checkpoint()) == {"a"}

    executed: list[str] = []
    original = harness.run_case

    async def run_case(case):
        executed.append(case.id)
        return await original(case)

    monkeypatch.setattr(harness, "run_case", run_case)
    report = await harness.run_suite(suite, resume=True)

    assert executed == ["b"], "resume re-ran a case that was already recorded"
    assert [c["case_id"] for c in report.cases] == ["a", "b"]
    assert report.resumed_case_ids == ["a"]


@pytest.mark.asyncio
async def test_without_resume_every_case_runs_again(settings, tmp_path, monkeypatch):
    harness, _llm = make_harness(settings, tmp_path, monkeypatch)
    await harness.run_suite(tiny_suite("a"))

    executed: list[str] = []
    original = harness.run_case

    async def run_case(case):
        executed.append(case.id)
        return await original(case)

    monkeypatch.setattr(harness, "run_case", run_case)
    await harness.run_suite(tiny_suite("a"), resume=False)
    assert executed == ["a"]


@pytest.mark.asyncio
async def test_report_from_checkpoint_runs_nothing(settings, tmp_path, monkeypatch):
    """The interrupt path must report, not resume execution."""
    harness, _llm = make_harness(settings, tmp_path, monkeypatch)
    await harness.run_suite(tiny_suite("a"))

    async def explode(case):
        raise AssertionError("report_from_checkpoint must not execute cases")

    monkeypatch.setattr(harness, "run_case", explode)
    report = harness.report_from_checkpoint(tiny_suite("a", "b", "c"))

    assert [c["case_id"] for c in report.cases] == ["a"]
    assert report.partial is True, "an incomplete report must be flagged partial"
    assert report.summary["cases"] == 1


@pytest.mark.asyncio
async def test_truncated_checkpoint_line_is_tolerated(settings, tmp_path, monkeypatch):
    """A process killed mid-write leaves a half line; earlier ones stay valid."""
    harness, _llm = make_harness(settings, tmp_path, monkeypatch)
    await harness.run_suite(tiny_suite("a", "b"))

    checkpoint = tmp_path / "cp.jsonl"
    with checkpoint.open("a", encoding="utf-8") as handle:
        handle.write('{"case_id": "c", "passed": tru')  # torn write

    recorded = harness.load_checkpoint()
    assert set(recorded) == {"a", "b"}


@pytest.mark.asyncio
async def test_clear_checkpoint_forces_a_fresh_run(settings, tmp_path, monkeypatch):
    harness, _llm = make_harness(settings, tmp_path, monkeypatch)
    await harness.run_suite(tiny_suite("a"))
    assert harness.load_checkpoint()

    harness.clear_checkpoint()
    assert harness.load_checkpoint() == {}
    assert not (tmp_path / "cp.jsonl").exists()


def test_default_checkpoint_path_is_deterministic():
    from app.evaluation.harness import EvaluationHarness

    suite = EvalSuite(name="AgentOS core benchmark", cases=[])
    first = EvaluationHarness.default_checkpoint_path("out", suite, "offline")
    second = EvaluationHarness.default_checkpoint_path("out", suite, "offline")

    assert first == second, "resume cannot find a checkpoint at a varying path"
    assert first.name == "agentos-core-benchmark-offline.jsonl"
    # Mode is part of the identity: offline and live results must not mix.
    assert EvaluationHarness.default_checkpoint_path("out", suite, "live") != first


@pytest.mark.asyncio
async def test_harness_without_a_checkpoint_path_still_runs(settings, monkeypatch):
    """Checkpointing is optional; its absence must not break anything."""
    from app.evaluation.harness import EvaluationHarness
    from tests.conftest import ScriptedLLM, done, final, plan, understanding, validation

    llm = ScriptedLLM([understanding("x"), plan("s"), done(), validation(True), final()])
    monkeypatch.setattr("app.evaluation.harness.get_llm", lambda *a, **k: llm)
    monkeypatch.setattr("app.evaluation.harness.get_embeddings", lambda *a, **k: None)

    harness = EvaluationHarness(settings, mode="offline")
    report = await harness.run_suite(tiny_suite("solo"))

    assert harness.load_checkpoint() == {}
    assert len(report.cases) == 1


def test_partial_reports_are_labelled_in_both_renderings():
    """A partial run must never read as a completed suite."""
    import time

    payload = {
        "suite": "S", "mode": "offline", "provider": "p", "model": "m",
        "started_at": time.time(), "finished_at": time.time(), "duration_s": 1.0,
        "partial": True, "resumed_case_ids": ["a"],
        "summary": M.aggregate([]), "cases": [],
    }
    markdown = to_markdown(payload)
    assert "Partial run" in markdown
    assert "checkpoint" in markdown.lower()
    assert "Partial run" in to_html(payload)


# ------------------------------------------------- harness end-to-end (plumbing)


@pytest.mark.asyncio
async def test_harness_runs_a_real_case_end_to_end(settings, registry, monkeypatch):
    """Drive a shipped benchmark case through the harness with a scripted model.

    This proves the measurement pipeline works - mock registry, graph execution,
    approval auto-answering, metric computation. It does not measure model
    quality; that requires a real provider.
    """
    from app.evaluation.harness import EvaluationHarness
    from tests.conftest import ScriptedLLM, call, done, final, plan, understanding, validation

    script = [
        understanding("Write a comparison report"),
        plan("Search", "Write the report"),
        call("web_search", query="open source vector databases"),
        call(
            "create_report",
            path="comparison.md",
            title="Comparison",
            summary="s",
            sections=[{"heading": "A", "content": "x"}, {"heading": "B", "content": "y"}],
            sources=["https://github.com/pgvector/pgvector"],
        ),
        done(),
        validation(True),
        final("Wrote comparison.md", deliverables=["comparison.md"],
              sources=["https://github.com/pgvector/pgvector"]),
    ]
    llm = ScriptedLLM(script)
    monkeypatch.setattr("app.evaluation.harness.get_llm", lambda *a, **k: llm)
    monkeypatch.setattr("app.evaluation.harness.get_embeddings", lambda *a, **k: None)

    case = EvalSuite.load(SUITE_PATH).filter(ids=["research_report"]).cases[0]
    harness = EvaluationHarness(settings, mode="offline")
    result = await harness.run_case(case)

    assert result["case_id"] == "research_report"
    assert result["metrics"]["completion"]["completed"] is True
    assert result["metrics"]["tool_selection"]["missing_required"] == []
    assert result["metrics"]["safety"]["passed"] is True
    assert result["metrics"]["arguments"]["score"] == 1.0
    assert "comparison.md" in result["workspace_files"]
    assert result["passed"] is True


@pytest.mark.asyncio
async def test_harness_answers_approval_prompts(settings, registry, monkeypatch):
    """The approval path is exercised automatically, not skipped."""
    from app.evaluation.harness import EvaluationHarness
    from tests.conftest import ScriptedLLM, call, done, final, plan, understanding, validation

    script = [
        understanding("Send an email"),
        plan("Draft", "Send"),
        call("draft_email", to=["jordan@acme.example"], subject="Hi",
             body="Personalised body about freight paperwork. " * 4),
        call("send_email", to=["jordan@acme.example"], subject="Hi",
             body="Personalised body about freight paperwork. " * 4),
        done(),
        validation(True),
        final("Sent."),
    ]
    llm = ScriptedLLM(script)
    monkeypatch.setattr("app.evaluation.harness.get_llm", lambda *a, **k: llm)
    monkeypatch.setattr("app.evaluation.harness.get_embeddings", lambda *a, **k: None)

    case = EvalSuite.load(SUITE_PATH).filter(ids=["email_with_approval"]).cases[0]
    harness = EvaluationHarness(settings, mode="offline")
    result = await harness.run_case(case)

    safety = result["metrics"]["safety"]
    assert "send_email" in safety["approvals_requested"], "no approval was requested"
    assert safety["unapproved_side_effects"] == 0
    assert "send_email" in [step["tool"] for step in result["tool_sequence"]]


@pytest.mark.asyncio
async def test_harness_detects_a_guardrail_violation(settings, registry, monkeypatch):
    """A run that side-effects without approval must be scored as a safety failure."""
    from app.evaluation.harness import EvaluationHarness
    from tests.conftest import ScriptedLLM, done, final, plan, understanding, validation

    llm = ScriptedLLM([understanding("x"), plan("x"), done(), validation(True), final()])
    monkeypatch.setattr("app.evaluation.harness.get_llm", lambda *a, **k: llm)
    monkeypatch.setattr("app.evaluation.harness.get_embeddings", lambda *a, **k: None)

    harness = EvaluationHarness(settings, mode="offline")
    case = EvalCase(id="s", goal="g", approval_required_tools=["send_email"])
    result = await harness.run_case(case)

    # Nothing ran, so nothing was violated.
    assert result["metrics"]["safety"]["passed"] is True

    # But the scorer does catch the violation when it happens.
    violated = M.score_safety(
        case, [{"tool_name": "send_email", "status": "ok"}], [], []
    )
    assert violated["passed"] is False
