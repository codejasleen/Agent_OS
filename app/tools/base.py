"""Tool abstraction.

A tool is the agent's only way to affect anything outside its own reasoning.
Making that boundary explicit is what turns "an LLM that emits text" into a
system with enforceable properties, so every tool declares:

    name             stable identifier the model calls
    description      what it does and when to use it
    Input            Pydantic model -> JSON Schema the model is shown
    Output           Pydantic model describing the success payload
    permission       AUTO | APPROVAL | BLOCKED, enforced in code
    side_effect      whether running it twice is observable to the outside world
    execute()        the actual work

`Tool.run()` owns everything cross-cutting - argument validation, timeouts,
retry with backoff, idempotency, trace emission - so an individual tool
implementation stays short and about its own domain.
"""

from __future__ import annotations

import abc
import asyncio
import hashlib
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC
from enum import Enum
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, Field, ValidationError

from app.config.settings import Settings
from app.models.base import ImagePart, ToolSpec
from app.models.json_utils import safe_dumps
from app.observability.trace import EventType, TraceRecorder
from app.services.workspace import Workspace, WorkspaceError

TInput = TypeVar("TInput", bound=BaseModel)


# --------------------------------------------------------------- taxonomy


class Permission(str, Enum):
    """What the application allows without a human in the loop."""

    AUTO = "AUTO"
    APPROVAL = "APPROVAL"
    BLOCKED = "BLOCKED"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ToolErrorCode(str, Enum):
    INVALID_ARGUMENTS = "invalid_arguments"
    PERMISSION_DENIED = "permission_denied"
    NOT_FOUND = "not_found"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    UPSTREAM_ERROR = "upstream_error"
    EXECUTION_ERROR = "execution_error"
    DEPENDENCY_MISSING = "dependency_missing"
    UNSAFE_INPUT = "unsafe_input"
    CANCELLED = "cancelled"


#: Errors worth retrying with backoff. Everything else is a bug in the
#: arguments or a hard failure, and retrying it just burns tokens.
RETRYABLE_CODES = {
    ToolErrorCode.TIMEOUT,
    ToolErrorCode.RATE_LIMIT,
    ToolErrorCode.UPSTREAM_ERROR,
}


class ToolError(BaseModel):
    code: ToolErrorCode
    message: str
    retryable: bool = False
    detail: dict[str, Any] | None = None
    #: A hint the agent can act on, e.g. "try search_knowledge_base instead".
    recovery_hint: str | None = None


class ToolFailure(Exception):
    """Raised inside `execute()` to fail a tool call with a typed error."""

    def __init__(
        self,
        message: str,
        *,
        code: ToolErrorCode = ToolErrorCode.EXECUTION_ERROR,
        retryable: bool | None = None,
        detail: dict[str, Any] | None = None,
        recovery_hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error = ToolError(
            code=code,
            message=message,
            retryable=code in RETRYABLE_CODES if retryable is None else retryable,
            detail=detail,
            recovery_hint=recovery_hint,
        )


class ArtifactRef(BaseModel):
    """Something durable the tool produced, surfaced in the final result."""

    kind: str = "file"
    name: str
    relative_path: str | None = None
    mime_type: str | None = None
    size_bytes: int | None = None
    description: str = ""
    data: dict[str, Any] | None = None


class ToolResult(BaseModel):
    tool_name: str = ""
    status: str = "ok"  # ok | error
    #: One line the model and the UI both read first.
    summary: str = ""
    output: Any = None
    error: ToolError | None = None
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    #: Images (e.g. browser screenshots) fed back to a vision model.
    images: list[ImagePart] = Field(default_factory=list, repr=False)
    metadata: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int = 0
    attempts: int = 1
    idempotent_replay: bool = False

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def observation_text(self, limit: int = 6000) -> str:
        """The textual observation handed back to the model."""
        if not self.ok and self.error is not None:
            lines = [f"ERROR [{self.error.code.value}]: {self.error.message}"]
            if self.error.recovery_hint:
                lines.append(f"Hint: {self.error.recovery_hint}")
            return "\n".join(lines)

        parts: list[str] = []
        if self.summary:
            parts.append(self.summary)
        if self.output is not None:
            parts.append(safe_dumps(self.output, limit=limit))
        if self.artifacts:
            names = ", ".join(a.relative_path or a.name for a in self.artifacts)
            parts.append(f"Artifacts created: {names}")
        return "\n".join(parts) if parts else "(no output)"

    def to_trace(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json", exclude={"images"})
        payload["image_count"] = len(self.images)
        return payload

    @classmethod
    def failure(cls, tool_name: str, error: ToolError) -> ToolResult:
        return cls(tool_name=tool_name, status="error", error=error, summary=error.message)


# ----------------------------------------------------------------- context


@dataclass
class ToolContext:
    """Everything a tool is allowed to reach.

    Passing this explicitly (rather than importing globals inside tools) is what
    makes tools unit-testable: a test constructs a context with a fake LLM, a
    temp workspace and a null trace, and the tool never notices.
    """

    task_id: uuid.UUID
    settings: Settings
    workspace: Workspace
    trace: TraceRecorder
    session_factory: Any = None
    llm: Any = None
    embeddings: Any = None
    browser: Any = None
    http: Any = None
    #: Free-form data supplied with the task (prospect details, form values...).
    task_context: dict[str, Any] = field(default_factory=dict)
    #: Set by the approval flow so a tool knows a human already signed off.
    approved: bool = False

    def idempotency_key(self, tool_name: str, arguments: dict[str, Any]) -> str:
        digest = hashlib.sha256(
            f"{self.task_id}|{tool_name}|{safe_dumps(_sorted(arguments))}".encode()
        ).hexdigest()
        return digest[:64]


def _sorted(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _sorted(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_sorted(v) for v in value]
    return value


# -------------------------------------------------------------------- tool


class Tool(abc.ABC, Generic[TInput]):
    """Base class for every capability the agent can invoke."""

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    #: Grouping used by the UI and the tool menu.
    category: ClassVar[str] = "general"
    Input: ClassVar[type[BaseModel]]
    Output: ClassVar[type[BaseModel] | None] = None

    permission: ClassVar[Permission] = Permission.AUTO
    risk: ClassVar[RiskLevel] = RiskLevel.LOW
    #: True when running the tool changes state outside AgentOS.
    side_effect: ClassVar[bool] = False
    #: True when repeating the call is safe (same args -> same effect).
    idempotent: ClassVar[bool] = True

    timeout_s: ClassVar[float] = 60.0
    max_attempts: ClassVar[int] = 3
    #: Set for tools whose full output is large; controls observation trimming.
    observation_limit: ClassVar[int] = 6000

    # ------------------------------------------------------------------
    @abc.abstractmethod
    async def execute(self, ctx: ToolContext, args: Any) -> ToolResult:
        """Do the work. Raise `ToolFailure` for typed errors."""

    # ------------------------------------------------------------------
    def spec(self, *, effective_permission: Permission | None = None) -> ToolSpec:
        """The tool as the model sees it.

        An instance method rather than a classmethod so a wrapper (the
        evaluation harness's mock tools) can present the real tool's identity
        and schema while substituting its behaviour.

        The permission is written into the description on purpose: a model that
        knows `send_email` will pause for approval plans better than one that
        discovers it by being interrupted. The description is a hint; the
        enforcement is in `PolicyEngine`.
        """
        permission = effective_permission or self.permission
        description = self.description.strip()
        if permission is Permission.APPROVAL:
            description += (
                "\n\n[HUMAN APPROVAL REQUIRED: calling this pauses the task until a "
                "person approves, edits, or rejects the action.]"
            )
        return ToolSpec(
            name=self.name,
            description=description,
            parameters=_tool_schema(self.Input),
        )

    # ------------------------------------------------------------------
    async def run(
        self,
        ctx: ToolContext,
        arguments: dict[str, Any],
        *,
        step_index: int | None = None,
        reasoning: str | None = None,
        allow_side_effects: bool = True,
    ) -> ToolResult:
        """Validated, traced, retried, idempotent execution of one tool call."""
        started = time.perf_counter()

        # -- defence in depth: a BLOCKED tool never runs, even if it somehow
        # -- reached this point without passing the policy node.
        if self.permission is Permission.BLOCKED:
            return await self._fail(
                ctx,
                ToolError(
                    code=ToolErrorCode.PERMISSION_DENIED,
                    message=f"tool '{self.name}' is blocked by policy and cannot be executed",
                ),
                arguments,
                step_index,
                started,
            )

        if self.side_effect and not allow_side_effects:
            return await self._fail(
                ctx,
                ToolError(
                    code=ToolErrorCode.PERMISSION_DENIED,
                    message=f"tool '{self.name}' has side effects and was not approved",
                    recovery_hint="Request human approval before calling this tool.",
                ),
                arguments,
                step_index,
                started,
            )

        # -- argument validation ---------------------------------------
        try:
            args = self.Input.model_validate(arguments or {})
        except ValidationError as exc:
            return await self._fail(
                ctx,
                ToolError(
                    code=ToolErrorCode.INVALID_ARGUMENTS,
                    message=f"invalid arguments for '{self.name}': {_format_validation(exc)}",
                    detail={"schema": _tool_schema(self.Input)},
                    recovery_hint="Re-issue the call with arguments matching the schema.",
                ),
                arguments,
                step_index,
                started,
            )

        await ctx.trace.emit(
            EventType.TOOL_START,
            node="execute",
            message=f"{self.name}",
            tool_name=self.name,
            tool_args=arguments,
            reasoning=reasoning,
            step_index=step_index,
        )

        # -- idempotency: has this exact side-effecting call already run? --
        key: str | None = None
        if self.side_effect and ctx.session_factory is not None:
            key = ctx.idempotency_key(self.name, arguments)
            replay = await self._check_idempotency(ctx, key)
            if replay is not None:
                replay.duration_ms = int((time.perf_counter() - started) * 1000)
                await ctx.trace.emit(
                    EventType.TOOL_RESULT,
                    node="execute",
                    message=f"{self.name} skipped - identical call already completed",
                    tool_name=self.name,
                    tool_args=arguments,
                    tool_result=replay.to_trace(),
                    step_index=step_index,
                )
                return replay

        # -- execution with retry --------------------------------------
        last_error: ToolError | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                result = await asyncio.wait_for(
                    self.execute(ctx, args), timeout=self.timeout_s
                )
                result.tool_name = self.name
                result.attempts = attempt
                result.duration_ms = int((time.perf_counter() - started) * 1000)

                if key is not None:
                    await self._record_idempotency(ctx, key, result)

                await ctx.trace.emit(
                    EventType.TOOL_RESULT,
                    node="execute",
                    message=result.summary or f"{self.name} completed",
                    tool_name=self.name,
                    tool_args=arguments,
                    tool_result=result.to_trace(),
                    step_index=step_index,
                    attempt=attempt,
                    latency_ms=result.duration_ms,
                )
                return result

            except ToolFailure as exc:
                last_error = exc.error
            except TimeoutError:
                last_error = ToolError(
                    code=ToolErrorCode.TIMEOUT,
                    message=f"'{self.name}' timed out after {self.timeout_s:.0f}s",
                    retryable=True,
                    recovery_hint="Retry, narrow the request, or use a different tool.",
                )
            except asyncio.CancelledError:
                raise
            except WorkspaceError as exc:
                last_error = ToolError(
                    code=ToolErrorCode.UNSAFE_INPUT, message=str(exc), retryable=False
                )
            except Exception as exc:  # noqa: BLE001 - a tool bug must not kill the run
                last_error = ToolError(
                    code=ToolErrorCode.EXECUTION_ERROR,
                    message=f"{type(exc).__name__}: {exc}",
                    retryable=False,
                )

            should_retry = last_error.retryable and attempt < self.max_attempts
            if not should_retry:
                break

            delay = min(0.5 * (2 ** (attempt - 1)), 8.0)
            await ctx.trace.emit(
                EventType.TOOL_RETRY,
                node="execute",
                level="warning",
                message=f"{self.name} failed ({last_error.code.value}); retrying in {delay:.1f}s",
                tool_name=self.name,
                error=last_error.model_dump(mode="json"),
                step_index=step_index,
                attempt=attempt,
            )
            await asyncio.sleep(delay)

        assert last_error is not None
        return await self._fail(ctx, last_error, arguments, step_index, started)

    # ------------------------------------------------------------------
    async def _fail(
        self,
        ctx: ToolContext,
        error: ToolError,
        arguments: dict[str, Any],
        step_index: int | None,
        started: float,
    ) -> ToolResult:
        result = ToolResult.failure(self.name, error)
        result.duration_ms = int((time.perf_counter() - started) * 1000)
        await ctx.trace.emit(
            EventType.TOOL_ERROR,
            node="execute",
            level="error",
            message=error.message,
            tool_name=self.name,
            tool_args=arguments,
            error=error.model_dump(mode="json"),
            step_index=step_index,
            latency_ms=result.duration_ms,
        )
        return result

    async def _check_idempotency(self, ctx: ToolContext, key: str) -> ToolResult | None:
        """Return a recorded result if this exact call already succeeded.

        This is what stops a timed-out `send_email` from being sent twice: the
        first attempt claims the key before doing the work, so a retry sees the
        claim and the recorded outcome instead of re-sending.
        """
        from app.db.models import ToolIdempotencyRecord

        async with ctx.session_factory() as session:
            row = await session.get(ToolIdempotencyRecord, key)
            if row is not None and row.status == "completed" and row.result:
                result = ToolResult.model_validate(row.result)
                result.idempotent_replay = True
                result.summary = (
                    f"{result.summary} (replayed: this exact call already completed)"
                ).strip()
                return result
            if row is None:
                session.add(
                    ToolIdempotencyRecord(
                        key=key,
                        task_id=ctx.task_id,
                        tool_name=self.name,
                        status="in_progress",
                    )
                )
                await session.commit()
        return None

    async def _record_idempotency(self, ctx: ToolContext, key: str, result: ToolResult) -> None:
        from datetime import datetime

        from app.db.models import ToolIdempotencyRecord

        if not result.ok:
            return
        async with ctx.session_factory() as session:
            row = await session.get(ToolIdempotencyRecord, key)
            if row is None:
                row = ToolIdempotencyRecord(key=key, task_id=ctx.task_id, tool_name=self.name)
                session.add(row)
            row.status = "completed"
            row.result = result.model_dump(mode="json", exclude={"images"})
            row.completed_at = datetime.now(UTC)
            await session.commit()


# ---------------------------------------------------------------- helpers


def _tool_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema for a tool input, with `$ref`s inlined.

    Providers disagree about `$defs`/`$ref` support; inlining once here means
    every adapter receives a schema it can send verbatim.
    """
    from app.models.base import _json_schema_for

    schema = _json_schema_for(model)
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return schema


def _format_validation(exc: ValidationError) -> str:
    problems = []
    for err in exc.errors()[:6]:
        location = ".".join(str(p) for p in err["loc"]) or "(root)"
        problems.append(f"{location}: {err['msg']}")
    return "; ".join(problems)
