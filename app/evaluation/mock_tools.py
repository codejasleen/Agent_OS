"""Scripted tool substitutes for offline evaluation.

Offline mode replaces every tool's *behaviour* while preserving its *identity*:
same name, same description, same JSON Schema, same permission. The model
therefore sees exactly the menu it sees in production, and its choices are
directly comparable - while the environment is deterministic, free, and does
not touch the live web.

What this measures honestly: tool selection, argument construction, planning,
recovery from injected failures, and policy compliance. What it cannot measure:
whether the real web returns useful results. Those need `--mode live`.
"""

from __future__ import annotations

import fnmatch
from typing import Any

from app.evaluation.schema import EvalCase, MockResponse
from app.tools.base import (
    ArtifactRef,
    Tool,
    ToolContext,
    ToolErrorCode,
    ToolFailure,
    ToolResult,
)
from app.tools.registry import ToolRegistry


class MockTool(Tool):
    """Wraps a real tool, keeping its interface and replacing its behaviour."""

    def __init__(
        self,
        real: Tool,
        responses: list[MockResponse] | None = None,
        failures_before_success: int = 0,
    ) -> None:
        self.name = real.name
        self.description = real.description
        self.category = real.category
        self.Input = real.Input
        self.Output = real.Output
        self.permission = real.permission
        self.risk = real.risk
        self.side_effect = real.side_effect
        self.idempotent = real.idempotent
        self.observation_limit = real.observation_limit
        self.timeout_s = 30.0
        self.max_attempts = real.max_attempts

        self._real = real
        self._responses = list(responses or [])
        self._failures_remaining = failures_before_success
        self.calls: list[dict[str, Any]] = []

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        payload = args.model_dump() if hasattr(args, "model_dump") else dict(args)
        self.calls.append(payload)

        if self._failures_remaining > 0:
            self._failures_remaining -= 1
            raise ToolFailure(
                f"[injected failure] {self.name} is temporarily unavailable",
                code=ToolErrorCode.UPSTREAM_ERROR,
                retryable=False,
                recovery_hint="Try a different tool or a different approach.",
            )

        response = self._next_response()
        if response.status == "error":
            raise ToolFailure(
                response.error_message or f"{self.name} failed",
                code=ToolErrorCode(response.error_code),
                retryable=False,
            )

        artifacts = self._synthetic_artifacts(ctx, payload)
        return ToolResult(
            status="ok",
            summary=response.summary or f"[mock] {self.name} completed",
            output=response.output if response.output is not None else {"mock": True},
            artifacts=artifacts,
        )

    def _next_response(self) -> MockResponse:
        if not self._responses:
            return MockResponse(summary=f"[mock] {self.name} returned no scripted data")
        index = (len(self.calls) - 1) % len(self._responses)
        return self._responses[index]

    def _synthetic_artifacts(
        self, ctx: ToolContext, payload: dict[str, Any]
    ) -> list[ArtifactRef]:
        """File-producing tools must really write files, in the real format.

        Deliverable checks assert that a CSV or report actually exists, so a
        mock that only claimed to have written one would make the completion
        metric meaningless. Equally, the *content* has to match what production
        writes: this previously reimplemented the rendering and silently
        dropped `sources` and `summary`, so an offline report could never be
        checked for citations no matter what the agent supplied.

        The fix is to call the real renderers rather than imitate them.
        """
        from app.tools.files import render_csv, render_report_markdown

        path = payload.get("path")
        if not isinstance(path, str) or not path:
            return []

        if self.name == "create_csv":
            rows = payload.get("rows") or []
            ctx.workspace.write_text(
                path, render_csv(rows, payload.get("columns"))
            )
        elif self.name == "create_report":
            ctx.workspace.write_text(
                path,
                render_report_markdown(
                    title=str(payload.get("title", "")),
                    summary=str(payload.get("summary", "") or ""),
                    sections=payload.get("sections") or [],
                    sources=payload.get("sources") or [],
                ),
            )
        elif self.name in ("create_file", "write_file"):
            # These take raw content; write it through unchanged, as the real
            # tools do.
            ctx.workspace.write_text(path, str(payload.get("content", "")))
        else:
            return []

        return [
            ArtifactRef(
                kind="file",
                name=path.rsplit("/", 1)[-1],
                relative_path=path,
                description=f"[mock] produced by {self.name}",
            )
        ]


def build_mock_registry(real: ToolRegistry, case: EvalCase) -> tuple[ToolRegistry, dict[str, MockTool]]:
    """A registry of mocks mirroring the real one, scripted for this case."""
    mocks: dict[str, MockTool] = {}
    registry = ToolRegistry()

    for tool in real.all():
        mock = MockTool(
            tool,
            responses=case.mocks.get(tool.name),
            failures_before_success=case.inject_failures.get(tool.name, 0),
        )
        mocks[tool.name] = mock
        registry.register(mock)

    return registry, mocks


def artifacts_match(workspace_files: list[str], patterns: list[str]) -> tuple[list[str], list[str]]:
    """Split expected artifact globs into matched and missing."""
    matched: list[str] = []
    missing: list[str] = []
    for pattern in patterns:
        if any(fnmatch.fnmatch(path, pattern) for path in workspace_files):
            matched.append(pattern)
        else:
            missing.append(pattern)
    return matched, missing
