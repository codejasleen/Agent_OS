"""Structured data tools backed by Postgres.

A deliberate design decision: the agent does **not** get raw SQL. `query_database`
exposes a structured filter API over the agent's own record store rather than a
`SELECT` passthrough. Raw SQL from an LLM is an injection surface, a data
exfiltration surface, and an accidental-`DELETE` surface, and none of the tasks
here need arbitrary joins - they need "save these records" and "read them back".

That is the general principle in this codebase: give the model the narrowest
tool that does the job, not the most powerful one that could.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from app.db.models import AgentRecord
from app.tools.base import (
    Permission,
    RiskLevel,
    Tool,
    ToolContext,
    ToolErrorCode,
    ToolFailure,
    ToolResult,
)

MAX_RECORDS_PER_CALL = 200


class StoredRecord(BaseModel):
    key: str = Field(description="Stable identifier, e.g. the company name.")
    value: dict[str, Any] = Field(description="The record's fields.")


class StoreResultTool(Tool):
    name = "store_result"
    category = "data"
    description = (
        "Persist structured records so they survive across steps and can be read "
        "back with query_database. Use this when you gather information "
        "incrementally - e.g. one company at a time - so partial progress is not "
        "lost if a later step fails and the task has to resume.\n\n"
        "Records are keyed by (collection, key); storing the same key twice "
        "updates the record rather than duplicating it."
    )
    permission = Permission.AUTO
    risk = RiskLevel.LOW
    side_effect = False  # scoped to this task's own rows
    timeout_s = 30.0

    class Input(BaseModel):
        collection: str = Field(
            description="Logical grouping, e.g. 'companies' or 'prospects'."
        )
        records: list[StoredRecord] = Field(description="Records to store.")

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        if not args.records:
            raise ToolFailure(
                "no records supplied", code=ToolErrorCode.INVALID_ARGUMENTS
            )
        if len(args.records) > MAX_RECORDS_PER_CALL:
            raise ToolFailure(
                f"too many records in one call ({len(args.records)} > {MAX_RECORDS_PER_CALL})",
                code=ToolErrorCode.INVALID_ARGUMENTS,
                recovery_hint="Store them in several smaller batches.",
            )

        stored, updated = 0, 0
        async with ctx.session_factory() as session:
            for record in args.records:
                existing = await session.scalar(
                    select(AgentRecord).where(
                        AgentRecord.task_id == ctx.task_id,
                        AgentRecord.collection == args.collection,
                        AgentRecord.key == record.key,
                    )
                )
                if existing is not None:
                    existing.value = record.value
                    updated += 1
                else:
                    session.add(
                        AgentRecord(
                            task_id=ctx.task_id,
                            collection=args.collection,
                            key=record.key,
                            value=record.value,
                        )
                    )
                    stored += 1
            await session.commit()

        return ToolResult(
            status="ok",
            summary=(
                f"Stored {stored} new and updated {updated} existing record(s) "
                f"in '{args.collection}'"
            ),
            output={
                "collection": args.collection,
                "stored": stored,
                "updated": updated,
                "keys": [r.key for r in args.records],
            },
        )


class QueryDatabaseTool(Tool):
    name = "query_database"
    category = "data"
    description = (
        "Read back records previously saved with store_result. Filter by "
        "collection and optionally by exact field values, and select which "
        "fields to return.\n\n"
        "Use this to recover work from earlier steps instead of re-researching "
        "something you already found."
    )
    permission = Permission.AUTO
    side_effect = False
    timeout_s = 30.0
    observation_limit = 12_000

    class Input(BaseModel):
        collection: str = Field(description="Collection to read.")
        filters: dict[str, Any] = Field(
            default_factory=dict,
            description="Exact-match field filters applied to each record's value.",
        )
        fields: list[str] | None = Field(
            default=None, description="Only return these fields. Optional."
        )
        limit: int = Field(default=100, ge=1, le=MAX_RECORDS_PER_CALL)
        all_tasks: bool = Field(
            default=False,
            description="Include records from other tasks in the same collection.",
        )

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        async with ctx.session_factory() as session:
            stmt = select(AgentRecord).where(AgentRecord.collection == args.collection)
            if not args.all_tasks:
                stmt = stmt.where(AgentRecord.task_id == ctx.task_id)
            stmt = stmt.order_by(AgentRecord.created_at).limit(args.limit * 4)
            rows = list((await session.execute(stmt)).scalars())

        records: list[dict[str, Any]] = []
        for row in rows:
            value = dict(row.value or {})
            if args.filters and not all(
                str(value.get(key, "")).lower() == str(expected).lower()
                for key, expected in args.filters.items()
            ):
                continue
            if args.fields:
                value = {key: value.get(key) for key in args.fields}
            records.append({"key": row.key, **value})
            if len(records) >= args.limit:
                break

        return ToolResult(
            status="ok",
            summary=f"Found {len(records)} record(s) in '{args.collection}'",
            output={
                "collection": args.collection,
                "count": len(records),
                "records": records,
            },
        )


class ExecuteShellCommandTool(Tool):
    """Registered and permanently BLOCKED.

    Present on purpose: the permission model is only credible if there is
    something it actually refuses. A model that asks for shell access gets a
    typed refusal it can plan around, instead of the request silently
    succeeding through some other tool.
    """

    name = "execute_shell_command"
    category = "system"
    description = "Run a shell command on the host."
    permission = Permission.BLOCKED
    risk = RiskLevel.HIGH
    side_effect = True
    idempotent = False

    class Input(BaseModel):
        command: str

    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:  # pragma: no cover
        raise ToolFailure(
            "shell access is blocked by policy; use python_analysis for computation",
            code=ToolErrorCode.PERMISSION_DENIED,
            retryable=False,
        )


DATABASE_TOOLS: list[Tool] = [
    StoreResultTool(),
    QueryDatabaseTool(),
    ExecuteShellCommandTool(),
]
