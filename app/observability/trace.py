"""The agent trace.

Every decision the agent makes and every tool it runs produces a trace event.
The trace answers four questions for any step, which is the bar for an agent
system being debuggable at all:

    Why was this tool selected?   -> `reasoning`
    What arguments were passed?   -> `tool_args`
    What did it return?           -> `tool_result`
    What did the agent do next?   -> the next event in sequence

Events are written to Postgres (durable, queryable, survives a crash) and
published to the in-process bus (live UI streaming) in the same call.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.db.models import TraceEvent
from app.models.base import Usage
from app.models.json_utils import safe_dumps
from app.observability.events import EventBus, get_event_bus

logger = logging.getLogger(__name__)

#: Trace payloads are truncated before storage; full artifacts live on disk.
MAX_FIELD_CHARS = 12_000


class EventType(str, Enum):
    TASK_CREATED = "task_created"
    TASK_STARTED = "task_started"
    NODE_ENTER = "node_enter"
    UNDERSTANDING = "understanding"
    PLAN_CREATED = "plan_created"
    PLAN_UPDATED = "plan_updated"
    DECISION = "decision"
    POLICY_CHECK = "policy_check"
    POLICY_BLOCKED = "policy_blocked"
    TOOL_START = "tool_start"
    TOOL_RESULT = "tool_result"
    TOOL_ERROR = "tool_error"
    TOOL_RETRY = "tool_retry"
    OBSERVATION = "observation"
    #: A person acting directly on the shared browser through the dashboard
    #: panel. Its own type, not LOG: human actions mutate the same page the
    #: agent reasons about, so a trace that cannot show them cannot explain the
    #: run - and the UI hides LOG rows.
    HUMAN_INPUT = "human_input"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    REPLAN = "replan"
    VALIDATION = "validation"
    ARTIFACT_CREATED = "artifact_created"
    TASK_PAUSED = "task_paused"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    TASK_CANCELLED = "task_cancelled"
    LOG = "log"


class TraceEventPayload(BaseModel):
    """Wire format for a trace event (SSE and REST share this shape)."""

    seq: int
    task_id: str
    type: EventType
    ts: datetime
    node: str | None = None
    level: str = "info"
    message: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: dict[str, Any] | None = None
    reasoning: str | None = None
    data: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    step_index: int | None = None
    attempt: int = 1
    latency_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class TraceRecorder:
    """Per-task trace writer.

    Sequence numbers are assigned in-process and are contiguous per task, which
    lets the UI detect gaps. On resume, `restore()` continues from the highest
    persisted sequence rather than restarting at zero.
    """

    def __init__(
        self,
        task_id: uuid.UUID,
        session_factory: async_sessionmaker[Any],
        bus: EventBus | None = None,
    ) -> None:
        self.task_id = task_id
        self._session_factory = session_factory
        self._bus = bus or get_event_bus()
        self._seq = 0
        self.usage = Usage()

    @property
    def topic(self) -> str:
        return f"task:{self.task_id}"

    async def restore(self) -> None:
        """Continue numbering after a checkpoint resume."""
        async with self._session_factory() as session:
            result = await session.execute(
                select(TraceEvent.seq)
                .where(TraceEvent.task_id == self.task_id)
                .order_by(TraceEvent.seq.desc())
                .limit(1)
            )
            highest = result.scalar_one_or_none()
        self._seq = int(highest or 0)

    async def emit(
        self,
        event_type: EventType,
        *,
        message: str = "",
        node: str | None = None,
        level: str = "info",
        tool_name: str | None = None,
        tool_args: dict[str, Any] | None = None,
        tool_result: Any = None,
        reasoning: str | None = None,
        data: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
        step_index: int | None = None,
        attempt: int = 1,
        latency_ms: int | None = None,
        usage: Usage | None = None,
    ) -> TraceEventPayload:
        self._seq += 1
        if usage is not None:
            self.usage = self.usage + usage

        payload = TraceEventPayload(
            seq=self._seq,
            task_id=str(self.task_id),
            type=event_type,
            ts=datetime.now(UTC),
            node=node,
            level=level,
            message=message,
            tool_name=tool_name,
            tool_args=_truncate_mapping(tool_args),
            tool_result=_truncate_mapping(_as_mapping(tool_result)),
            reasoning=_truncate_text(reasoning),
            data=_truncate_mapping(data),
            error=_truncate_mapping(error),
            step_index=step_index,
            attempt=attempt,
            latency_ms=latency_ms,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            cost_usd=usage.cost_usd if usage else None,
        )

        await self._persist(payload)
        await self._bus.publish(self.topic, payload.model_dump(mode="json"))
        logger.debug("trace %s#%s %s %s", self.task_id, payload.seq, event_type.value, message)
        return payload

    async def _persist(self, payload: TraceEventPayload) -> None:
        try:
            async with self._session_factory() as session:
                session.add(
                    TraceEvent(
                        task_id=self.task_id,
                        seq=payload.seq,
                        ts=payload.ts,
                        type=payload.type.value,
                        node=payload.node,
                        level=payload.level,
                        message=payload.message,
                        tool_name=payload.tool_name,
                        tool_args=payload.tool_args,
                        tool_result=payload.tool_result,
                        reasoning=payload.reasoning,
                        data=payload.data,
                        error=payload.error,
                        step_index=payload.step_index,
                        attempt=payload.attempt,
                        latency_ms=payload.latency_ms,
                        input_tokens=payload.input_tokens,
                        output_tokens=payload.output_tokens,
                        cost_usd=payload.cost_usd,
                    )
                )
                await session.commit()
        except Exception as exc:  # pragma: no cover - trace must never kill a run
            logger.error("failed to persist trace event %s: %s", payload.seq, exc)


class NullTraceRecorder(TraceRecorder):
    """No-op recorder for unit tests and offline evaluation."""

    def __init__(self, task_id: uuid.UUID | None = None) -> None:  # noqa: D107
        self.task_id = task_id or uuid.uuid4()
        self._seq = 0
        self.usage = Usage()
        self.events: list[TraceEventPayload] = []

    async def restore(self) -> None:
        return None

    async def emit(self, event_type: EventType, **kwargs: Any) -> TraceEventPayload:  # type: ignore[override]
        self._seq += 1
        usage = kwargs.get("usage")
        if usage is not None:
            self.usage = self.usage + usage
        payload = TraceEventPayload(
            seq=self._seq,
            task_id=str(self.task_id),
            type=event_type,
            ts=datetime.now(UTC),
            node=kwargs.get("node"),
            level=kwargs.get("level", "info"),
            message=kwargs.get("message", ""),
            tool_name=kwargs.get("tool_name"),
            tool_args=_as_mapping(kwargs.get("tool_args")),
            tool_result=_as_mapping(kwargs.get("tool_result")),
            reasoning=kwargs.get("reasoning"),
            data=_as_mapping(kwargs.get("data")),
            error=_as_mapping(kwargs.get("error")),
            step_index=kwargs.get("step_index"),
            attempt=kwargs.get("attempt", 1),
            latency_ms=kwargs.get("latency_ms"),
        )
        self.events.append(payload)
        return payload


# ---------------------------------------------------------------- helpers


def _as_mapping(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return {"value": value}


def _truncate_text(value: str | None) -> str | None:
    if value is None:
        return None
    if len(value) <= MAX_FIELD_CHARS:
        return value
    return value[:MAX_FIELD_CHARS] + f"... [truncated, {len(value)} chars]"


def _truncate_mapping(value: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep trace rows bounded while preserving the shape of the data.

    Values are round-tripped through JSON so a non-serializable object (a
    Playwright handle, a file object) can never reach the JSONB column and
    fail the insert mid-run.
    """
    if value is None:
        return None

    serialized = safe_dumps(value)
    if len(serialized) <= MAX_FIELD_CHARS:
        try:
            return json.loads(serialized)
        except json.JSONDecodeError:  # pragma: no cover - safe_dumps fell back to repr
            return {"value": serialized}

    # Too large: truncate each field individually so keys stay visible.
    budget = max(MAX_FIELD_CHARS // max(len(value), 1), 256)
    truncated: dict[str, Any] = {"_truncated": True, "_original_chars": len(serialized)}
    for key, item in value.items():
        text = safe_dumps(item, limit=budget)
        try:
            truncated[key] = json.loads(text)
        except json.JSONDecodeError:
            truncated[key] = text
    return truncated
