"""File tools, scoped to the task workspace.

Every path is resolved through `Workspace`, so these tools physically cannot
read or write outside `WORKSPACE_ROOT/<task_id>/`. `delete_file` is registered
and permanently BLOCKED - it exists so the permission layer has a real blocked
capability to enforce, and so the agent gets a clear refusal rather than
hallucinating that deletion happened.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from app.tools.base import (
    ArtifactRef,
    Permission,
    RiskLevel,
    Tool,
    ToolContext,
    ToolErrorCode,
    ToolFailure,
    ToolResult,
)


class ListFilesTool(Tool):
    name = "list_files"
    category = "files"
    description = (
        "List the files currently in the task workspace, with sizes. Use this to "
        "check what you have already produced before creating something new."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 10.0

    class Input(BaseModel):
        subdirectory: str = Field(default=".", description="Subdirectory to list.")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        entries = ctx.workspace.list_files(args.subdirectory)
        return ToolResult(
            status="ok",
            summary=f"{len(entries)} file(s) in workspace",
            output={"files": entries},
        )


class ReadFileTool(Tool):
    name = "read_file"
    category = "files"
    description = (
        "Read a UTF-8 text file from the task workspace. Returns the content, "
        "truncated to max_chars."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 15.0

    class Input(BaseModel):
        path: str = Field(description="Workspace-relative path, e.g. 'report.md'.")
        max_chars: int = Field(default=20_000, ge=100, le=200_000)

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        content = ctx.workspace.read_text(args.path, max_chars=args.max_chars)
        return ToolResult(
            status="ok",
            summary=f"Read {args.path} ({len(content)} chars)",
            output={"path": args.path, "content": content},
        )


class CreateFileTool(Tool):
    name = "create_file"
    category = "files"
    description = (
        "Create a new text file in the task workspace. Fails if the file already "
        "exists - use write_file to overwrite or append."
    )
    permission = Permission.AUTO
    risk = RiskLevel.LOW
    side_effect = False  # workspace-local; nothing outside AgentOS observes it
    timeout_s = 15.0

    class Input(BaseModel):
        path: str = Field(description="Workspace-relative path.")
        content: str = Field(description="Full file content.")
        description: str = Field(default="", description="What this file is, for the user.")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        if ctx.workspace.exists(args.path):
            raise ToolFailure(
                f"{args.path} already exists",
                code=ToolErrorCode.EXECUTION_ERROR,
                recovery_hint="Use write_file with mode='overwrite' if you meant to replace it.",
            )
        path = ctx.workspace.write_text(args.path, args.content, overwrite=False)
        return _file_result(ctx, path, args.path, args.description, "file")


class WriteFileTool(Tool):
    name = "write_file"
    category = "files"
    description = (
        "Write to a file in the task workspace, overwriting or appending. Use "
        "mode='append' to add to an existing file without re-sending its content."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 15.0

    class Input(BaseModel):
        path: str = Field(description="Workspace-relative path.")
        content: str = Field(description="Content to write.")
        mode: str = Field(default="overwrite", pattern="^(overwrite|append)$")
        description: str = Field(default="")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        if args.mode == "append":
            path = ctx.workspace.append_text(args.path, args.content)
        else:
            path = ctx.workspace.write_text(args.path, args.content, overwrite=True)
        return _file_result(ctx, path, args.path, args.description, "file")


class CreateCsvTool(Tool):
    name = "create_csv"
    category = "files"
    description = (
        "Create a CSV file from a list of row objects. Columns are taken from "
        "the `columns` argument, or inferred from the union of keys across rows. "
        "Missing values are written as empty cells rather than failing."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 20.0

    class Input(BaseModel):
        path: str = Field(description="Workspace-relative path ending in .csv")
        rows: list[dict[str, Any]] = Field(description="Row objects, one per record.")
        columns: list[str] | None = Field(
            default=None, description="Explicit column order. Optional."
        )
        description: str = Field(default="")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        if not args.rows:
            raise ToolFailure(
                "cannot create a CSV with zero rows",
                code=ToolErrorCode.INVALID_ARGUMENTS,
                recovery_hint="Gather the data first, then call create_csv.",
            )

        columns = args.columns or _infer_columns(args.rows)
        path_name = args.path if args.path.endswith(".csv") else f"{args.path}.csv"
        path = ctx.workspace.write_text(path_name, render_csv(args.rows, columns))

        result = _file_result(ctx, path, path_name, args.description, "csv")
        result.summary = f"Wrote {len(args.rows)} rows x {len(columns)} columns to {path_name}"
        result.output = {
            "path": path_name,
            "rows": len(args.rows),
            "columns": columns,
            "preview": args.rows[:3],
        }
        return result


class ReportSection(BaseModel):
    heading: str
    content: str


def _section_parts(section: Any) -> tuple[str, str]:
    """Accept either a `ReportSection` or the raw dict a tool call carries."""
    if isinstance(section, dict):
        return str(section.get("heading", "")), str(section.get("content", ""))
    return str(getattr(section, "heading", "")), str(getattr(section, "content", ""))


def render_report_markdown(
    *,
    title: str,
    summary: str = "",
    sections: list[Any] | None = None,
    sources: list[str] | None = None,
    generated_at: datetime | None = None,
) -> str:
    """Render a report to Markdown.

    Shared by the real tool and by the evaluation harness's mock, so offline
    runs produce byte-comparable structure to production. When the mock
    reimplemented this it silently dropped `sources`, which made the artifact
    useless as evidence of whether the agent cited anything.
    """
    stamp = (generated_at or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"# {title}", "", f"*Generated by AgentOS on {stamp}*", ""]

    if summary:
        lines += ["## Summary", "", summary, ""]

    for section in sections or []:
        heading, content = _section_parts(section)
        lines += [f"## {heading}", "", content, ""]

    if sources:
        lines += ["## Sources", ""]
        lines += [f"{i}. {src}" for i, src in enumerate(sources, start=1)]
        lines.append("")

    return "\n".join(lines)


def render_csv(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    """Render rows to CSV. Shared with the mock for the same reason."""
    resolved = columns or _infer_columns(rows)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=resolved, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _cell(row.get(key)) for key in resolved})
    return buffer.getvalue()


class CreateReportTool(Tool):
    name = "create_report"
    category = "files"
    description = (
        "Create a structured Markdown report from a title and a list of sections. "
        "Use this for the final deliverable of a research or analysis task. "
        "Include a 'Sources' section with URLs so the report is verifiable."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 20.0

    class Input(BaseModel):
        path: str = Field(description="Workspace-relative path ending in .md")
        title: str
        summary: str = Field(default="", description="Executive summary paragraph.")
        sections: list[ReportSection] = Field(default_factory=list)
        sources: list[str] = Field(default_factory=list, description="URLs or document names.")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        markdown = render_report_markdown(
            title=args.title,
            summary=args.summary,
            sections=args.sections,
            sources=args.sources,
        )
        path_name = args.path if args.path.endswith(".md") else f"{args.path}.md"
        path = ctx.workspace.write_text(path_name, markdown)

        result = _file_result(ctx, path, path_name, args.title, "report")
        result.summary = (
            f"Wrote report '{args.title}' with {len(args.sections)} sections "
            f"and {len(args.sources)} sources to {path_name}"
        )
        return result


class DeleteFileTool(Tool):
    """Permanently blocked. See module docstring."""

    name = "delete_file"
    category = "files"
    description = "Delete a file from the workspace."
    permission = Permission.BLOCKED
    risk = RiskLevel.HIGH
    side_effect = True
    idempotent = False

    class Input(BaseModel):
        path: str

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:  # pragma: no cover
        # Unreachable: `Tool.run` refuses BLOCKED tools before dispatch, and the
        # policy engine keeps this tool out of the model's menu entirely.
        raise ToolFailure(
            "delete_file is blocked by policy",
            code=ToolErrorCode.PERMISSION_DENIED,
            retryable=False,
        )


# ---------------------------------------------------------------- helpers


def _file_result(
    ctx: ToolContext, path: Any, relative: str, description: str, kind: str
) -> ToolResult:
    size = path.stat().st_size
    return ToolResult(
        status="ok",
        summary=f"Wrote {relative} ({size} bytes)",
        output={"path": relative, "size_bytes": size},
        artifacts=[
            ArtifactRef(
                kind=kind,
                name=relative.rsplit("/", 1)[-1],
                relative_path=relative,
                size_bytes=size,
                description=description,
                mime_type=_guess_mime(relative),
            )
        ],
    )


def _guess_mime(path: str) -> str:
    suffix = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    return {
        "csv": "text/csv",
        "md": "text/markdown",
        "json": "application/json",
        "txt": "text/plain",
        "html": "text/html",
        "png": "image/png",
    }.get(suffix, "application/octet-stream")


def _infer_columns(rows: list[dict[str, Any]]) -> list[str]:
    """Union of keys, preserving first-seen order for stable output."""
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    return columns


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


FILE_TOOLS: list[Tool] = [
    ListFilesTool(),
    ReadFileTool(),
    CreateFileTool(),
    WriteFileTool(),
    CreateCsvTool(),
    CreateReportTool(),
    DeleteFileTool(),
]
