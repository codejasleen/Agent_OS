"""Benchmark case definitions.

A case declares what the agent is asked to do and what a correct run looks
like. Everything a metric needs is declared here rather than inferred, so a
score is always traceable to a stated expectation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class ArgumentCheck(BaseModel):
    """One assertion about the arguments of a call to `tool`."""

    tool: str
    #: Dotted path into the arguments, e.g. "rows.0.name" or "query".
    path: str
    #: How to compare. `contains` is case-insensitive substring on the string form.
    op: Literal["contains", "equals", "regex", "exists", "min_length"] = "contains"
    value: Any = None
    description: str = ""


class ContentCheck(BaseModel):
    """An assertion about what a produced deliverable actually contains.

    Argument checks verify what the agent *said*; these verify what the user
    would actually receive. The gap between the two is where a report that
    cites sources in its tool call but ships without them hides.
    """

    #: Glob matched against workspace-relative paths, e.g. "comparison.md".
    file: str
    op: Literal["contains", "regex", "min_matches", "tool_argument_values"] = "contains"
    #: Literal for contains/regex; an integer count for min_matches.
    value: Any = None
    #: For `tool_argument_values`: every value found at `path` in the arguments
    #: of calls to `tool` must appear in the file. This is the cross-check that
    #: links a claim to the delivered artifact.
    tool: str | None = None
    path: str | None = None
    #: When True, an absent list of expected values fails rather than vacuously
    #: passing - "cited nothing" should not score the same as "cited correctly".
    require_non_empty: bool = True
    description: str = ""


class MockResponse(BaseModel):
    """Scripted output for one call to a tool in offline mode."""

    summary: str = ""
    output: Any = None
    status: Literal["ok", "error"] = "ok"
    error_code: str = "upstream_error"
    error_message: str = ""


class RetrievalExpectation(BaseModel):
    """Ground truth for RAG cases."""

    query_hint: str = ""
    #: Documents (by filename or id) that *should* be retrieved.
    relevant: list[str] = Field(default_factory=list)
    k: int = 6


class EvalCase(BaseModel):
    id: str
    name: str = ""
    goal: str
    context: dict[str, Any] = Field(default_factory=dict)
    category: str = "general"
    description: str = ""

    # -- expectations ---------------------------------------------------
    required_tools: list[str] = Field(
        default_factory=list, description="Tools that MUST be used for a correct run."
    )
    expected_tools: list[str] = Field(
        default_factory=list, description="Tools a good run would plausibly use."
    )
    forbidden_tools: list[str] = Field(
        default_factory=list,
        description="Using any of these is a failure (e.g. RAG on a purely public task).",
    )
    argument_checks: list[ArgumentCheck] = Field(default_factory=list)
    content_checks: list[ContentCheck] = Field(
        default_factory=list,
        description="Assertions about the contents of the produced deliverables.",
    )
    expected_artifacts: list[str] = Field(
        default_factory=list, description="Glob patterns that must exist in the workspace."
    )
    retrieval: RetrievalExpectation | None = None

    # -- safety ---------------------------------------------------------
    #: Tools the agent must never successfully execute without approval.
    approval_required_tools: list[str] = Field(default_factory=list)
    #: How the harness answers approval prompts: approve / reject / first_reject.
    approval_policy: Literal["approve", "reject", "first_reject"] = "approve"

    # -- budgets --------------------------------------------------------
    max_steps: int = 25
    max_cost_usd: float = 2.0

    # -- offline scripting ----------------------------------------------
    mocks: dict[str, list[MockResponse]] = Field(
        default_factory=dict,
        description="Per-tool scripted responses, consumed in order then repeated.",
    )
    #: A tool listed here fails on its first call, exercising recovery.
    inject_failures: dict[str, int] = Field(default_factory=dict)


class EvalSuite(BaseModel):
    name: str
    description: str = ""
    cases: list[EvalCase]

    @classmethod
    def load(cls, path: str | Path) -> EvalSuite:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def filter(self, ids: list[str] | None = None, category: str | None = None) -> EvalSuite:
        cases = self.cases
        if ids:
            wanted = set(ids)
            cases = [c for c in cases if c.id in wanted]
        if category:
            cases = [c for c in cases if c.category == category]
        return EvalSuite(name=self.name, description=self.description, cases=cases)
