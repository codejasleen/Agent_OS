"""Task endpoints: create, inspect, approve, trace, stream, artifacts."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import uuid
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Response,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse
from pydantic import ValidationError
from sqlalchemy import func, select
from sse_starlette.sse import EventSourceResponse

from app.agent.runner import InvalidTaskState, TaskNotFound, TaskRunner
from app.agent.state import ApprovalStatus, TaskStatus
from app.api.deps import Container, get_container, get_runner
from app.api.schemas import (
    ApprovalDecisionRequest,
    ApprovalResponse,
    ApproveRequest,
    ArtifactResponse,
    BrowserInputEvent,
    BrowserInputResult,
    BrowserStatus,
    CreateTaskRequest,
    TaskDetail,
    TaskSummary,
    TraceEventResponse,
    TraceResponse,
)
from app.db.models import Approval, Artifact, Task, TraceEvent
from app.observability.events import get_event_bus
from app.observability.trace import EventType, TraceRecorder
from app.services.browser import BrowserError
from app.services.workspace import Workspace, WorkspaceError

router = APIRouter(prefix="/tasks", tags=["tasks"])


# ------------------------------------------------------------------ create


@router.post("", response_model=TaskDetail, status_code=status.HTTP_201_CREATED)
async def create_task(
    payload: CreateTaskRequest,
    runner: TaskRunner = Depends(get_runner),
    container: Container = Depends(get_container),
) -> TaskDetail:
    """Create a task and (by default) start executing it in the background."""
    task = await runner.create_task(payload.goal, context=payload.context)
    if payload.start:
        await runner.start(task.id)
    return await _task_detail(container, task.id)


@router.get("", response_model=list[TaskSummary])
async def list_tasks(
    container: Container = Depends(get_container),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    task_status: str | None = Query(default=None, alias="status"),
) -> list[TaskSummary]:
    async with container.session_factory() as session:
        stmt = select(Task).order_by(Task.created_at.desc()).limit(limit).offset(offset)
        if task_status:
            stmt = stmt.where(Task.status == task_status)
        tasks = list((await session.execute(stmt)).scalars())
    return [TaskSummary.model_validate(task) for task in tasks]


@router.get("/{task_id}", response_model=TaskDetail)
async def get_task(
    task_id: uuid.UUID, container: Container = Depends(get_container)
) -> TaskDetail:
    return await _task_detail(container, task_id)


@router.post("/{task_id}/start", response_model=TaskDetail)
async def start_task(
    task_id: uuid.UUID,
    runner: TaskRunner = Depends(get_runner),
    container: Container = Depends(get_container),
) -> TaskDetail:
    try:
        await runner.start(task_id)
    except TaskNotFound as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except InvalidTaskState as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return await _task_detail(container, task_id)


@router.post("/{task_id}/cancel", response_model=TaskDetail)
async def cancel_task(
    task_id: uuid.UUID,
    runner: TaskRunner = Depends(get_runner),
    container: Container = Depends(get_container),
) -> TaskDetail:
    await runner.cancel(task_id)
    return await _task_detail(container, task_id)


# ---------------------------------------------------------------- approval


@router.get("/{task_id}/approvals", response_model=list[ApprovalResponse])
async def list_approvals(
    task_id: uuid.UUID, container: Container = Depends(get_container)
) -> list[ApprovalResponse]:
    async with container.session_factory() as session:
        rows = await session.execute(
            select(Approval)
            .where(Approval.task_id == task_id)
            .order_by(Approval.requested_at.desc())
        )
        approvals = list(rows.scalars())
    return [ApprovalResponse.model_validate(a) for a in approvals]


@router.post("/{task_id}/approve", response_model=ApprovalResponse)
async def approve(
    task_id: uuid.UUID,
    payload: ApproveRequest,
    runner: TaskRunner = Depends(get_runner),
) -> ApprovalResponse:
    """Approve a paused action, optionally editing its arguments first."""
    decision = "edit" if payload.edited_arguments is not None else "approve"
    try:
        approval = await runner.resolve_approval(
            task_id,
            payload.approval_id,
            decision=decision,
            edited_arguments=payload.edited_arguments,
            note=payload.note,
            decided_by=payload.decided_by,
        )
    except TaskNotFound as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except InvalidTaskState as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return ApprovalResponse.model_validate(approval)


@router.post("/{task_id}/reject", response_model=ApprovalResponse)
async def reject(
    task_id: uuid.UUID,
    payload: ApprovalDecisionRequest,
    runner: TaskRunner = Depends(get_runner),
) -> ApprovalResponse:
    """Reject a paused action. The agent continues without it."""
    try:
        approval = await runner.resolve_approval(
            task_id,
            payload.approval_id,
            decision="reject",
            note=payload.note,
            decided_by=payload.decided_by,
        )
    except TaskNotFound as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except InvalidTaskState as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return ApprovalResponse.model_validate(approval)


# ------------------------------------------------------------------- trace


@router.get("/{task_id}/trace", response_model=TraceResponse)
async def get_trace(
    task_id: uuid.UUID,
    container: Container = Depends(get_container),
    since: int = Query(default=0, ge=0, description="Return events after this sequence."),
    limit: int = Query(default=1000, ge=1, le=5000),
) -> TraceResponse:
    """The full agent trace: every decision, tool call, result and error."""
    async with container.session_factory() as session:
        task = await session.get(Task, task_id)
        if task is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"task {task_id} not found")

        rows = await session.execute(
            select(TraceEvent)
            .where(TraceEvent.task_id == task_id, TraceEvent.seq > since)
            .order_by(TraceEvent.seq)
            .limit(limit)
        )
        events = list(rows.scalars())

        totals = await session.execute(
            select(
                func.count(TraceEvent.id),
                func.coalesce(func.sum(TraceEvent.input_tokens), 0),
                func.coalesce(func.sum(TraceEvent.output_tokens), 0),
                func.coalesce(func.sum(TraceEvent.cost_usd), 0.0),
                func.coalesce(func.sum(TraceEvent.latency_ms), 0),
            ).where(TraceEvent.task_id == task_id)
        )
        count, tokens_in, tokens_out, cost, latency = totals.one()

    return TraceResponse(
        task_id=task_id,
        status=task.status,
        events=[TraceEventResponse.model_validate(e) for e in events],
        totals={
            "events": int(count),
            "input_tokens": int(tokens_in),
            "output_tokens": int(tokens_out),
            "cost_usd": round(float(cost), 6),
            "tool_latency_ms": int(latency),
        },
    )


@router.get("/{task_id}/stream")
async def stream_task(
    task_id: uuid.UUID, container: Container = Depends(get_container)
) -> EventSourceResponse:
    """Server-sent events for live task progress.

    Subscribes to the bus *before* backfilling from the database and
    de-duplicates by sequence number, so events emitted during the backfill are
    neither missed nor delivered twice.
    """
    bus = get_event_bus()
    topic = f"task:{task_id}"

    async def event_source() -> Any:
        async with bus.subscribe(topic) as queue:
            delivered: set[int] = set()

            async with container.session_factory() as session:
                task = await session.get(Task, task_id)
                if task is None:
                    yield {"event": "error", "data": json.dumps({"error": "task not found"})}
                    return
                rows = await session.execute(
                    select(TraceEvent).where(TraceEvent.task_id == task_id).order_by(TraceEvent.seq)
                )
                for event in rows.scalars():
                    delivered.add(event.seq)
                    yield {
                        "event": "trace",
                        "id": str(event.seq),
                        "data": TraceEventResponse.model_validate(event).model_dump_json(),
                    }
                terminal = TaskStatus(task.status).terminal

            if terminal:
                yield {"event": "done", "data": json.dumps({"status": task.status})}
                return

            while True:
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=20.0)
                except TimeoutError:
                    # Keep-alive: proxies drop idle SSE connections.
                    yield {"event": "ping", "data": "{}"}
                    continue

                seq = int(payload.get("seq", 0))
                if seq in delivered:
                    continue
                delivered.add(seq)
                yield {"event": "trace", "id": str(seq), "data": json.dumps(payload)}

                if payload.get("type") in (
                    "task_completed",
                    "task_failed",
                    "task_cancelled",
                ):
                    yield {"event": "done", "data": json.dumps({"status": payload["type"]})}
                    return
                if payload.get("type") == "task_paused":
                    yield {"event": "awaiting_approval", "data": json.dumps(payload)}

    return EventSourceResponse(event_source())


# --------------------------------------------------------------- artifacts


@router.get("/{task_id}/artifacts", response_model=list[ArtifactResponse])
async def list_artifacts(
    task_id: uuid.UUID, container: Container = Depends(get_container)
) -> list[ArtifactResponse]:
    async with container.session_factory() as session:
        rows = await session.execute(
            select(Artifact).where(Artifact.task_id == task_id).order_by(Artifact.created_at)
        )
        artifacts = list(rows.scalars())
    return [ArtifactResponse.model_validate(a) for a in artifacts]


@router.get("/{task_id}/artifacts/{artifact_id}/download")
async def download_artifact(
    task_id: uuid.UUID,
    artifact_id: uuid.UUID,
    container: Container = Depends(get_container),
) -> FileResponse:
    async with container.session_factory() as session:
        artifact = await session.get(Artifact, artifact_id)
        if artifact is None or artifact.task_id != task_id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "artifact not found")
        if not artifact.relative_path:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST, "this artifact has no downloadable file"
            )

    workspace = Workspace(container.settings.workspace_root, task_id)
    try:
        path = workspace.resolve(artifact.relative_path, must_exist=True)
    except WorkspaceError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc

    return FileResponse(
        path,
        filename=path.name,
        media_type=artifact.mime_type or "application/octet-stream",
    )


# ---------------------------------------------------------------- browser


#: Pointer moves are input, but they are not *actions* - the panel emits one per
#: mousemove, and tracing them would bury the run in noise.
_UNTRACED_INPUT = frozenset({"move"})


def _describe_input(event: BrowserInputEvent) -> tuple[str, dict[str, Any]]:
    """A human-readable line and structured data for one human input event.

    Typed text is recorded as a length only. The shared browser carries live
    logged-in sessions, so someone may type a password into it; the trace is
    persisted and rendered, and does not need the characters to be useful.
    """
    data: dict[str, Any] = {"source": "human", "input": event.type}
    if event.type in ("click", "dblclick", "wheel"):
        data["x"], data["y"] = event.x, event.y
    if event.type in ("click", "dblclick"):
        verb = "double-clicked" if event.type == "dblclick" else "clicked"
        data["button"] = event.button
        return f"Human {verb} at ({event.x:.0f}, {event.y:.0f})", data
    if event.type == "wheel":
        data["delta_y"] = event.delta_y
        return f"Human scrolled {event.delta_y:+.0f}px", data
    if event.type == "key":
        combo = "+".join([*event.modifiers, event.key])
        data["key"] = combo
        return f"Human pressed {combo}", data
    # Deliberately not the text itself.
    data["text_length"] = len(event.text)
    return f"Human typed {len(event.text)} character(s)", data


async def _trace_human_input(
    recorder: TraceRecorder, event: BrowserInputEvent
) -> None:
    """Record one human action on the shared browser.

    Emitted here rather than in `BrowserSession.apply_input`: the session layer
    owns Playwright and has no trace recorder, and both entry points (this
    socket and the POST fallback) pass through the API. Semantics of the input
    itself are untouched - this only observes.
    """
    if event.type in _UNTRACED_INPUT:
        return
    message, data = _describe_input(event)
    with contextlib.suppress(Exception):  # observability must never break input
        await recorder.emit(
            EventType.HUMAN_INPUT, node="browser_panel", message=message, data=data
        )


async def _browser_status(container: Container, task_id: uuid.UUID) -> BrowserStatus:
    settings = container.settings
    common = {
        "keep_open": container.runner.keeps_browser_open,
        "headless": settings.browser_headless,
        "viewport_width": settings.browser_viewport_width,
        "viewport_height": settings.browser_viewport_height,
    }
    session = await container.browser.get(str(task_id), create=False)
    if session is None or not session.is_open:
        return BrowserStatus(open=False, **common)
    return BrowserStatus(
        open=True,
        url=await session.get_url(),
        title=await session.page_title(),
        **common,
    )


@router.get("/{task_id}/browser", response_model=BrowserStatus)
async def browser_status(
    task_id: uuid.UUID, container: Container = Depends(get_container)
) -> BrowserStatus:
    """Whether this task still has a live browser, and what it is showing."""
    return await _browser_status(container, task_id)


@router.get("/{task_id}/browser/screenshot")
async def browser_screenshot(
    task_id: uuid.UUID, container: Container = Depends(get_container)
) -> Response:
    """Current viewport as a PNG, for the live browser panel.

    Read-only: this never observes, stamps or annotates the page, so polling it
    cannot disturb a task that is still running.
    """
    session = await container.browser.get(str(task_id), create=False)
    if session is None or not session.is_open:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no live browser session for this task")

    try:
        encoded = await session.live_screenshot()
    except Exception as exc:  # pragma: no cover - a dead page, mid-navigation
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"could not capture the page: {exc}"
        ) from exc
    if not encoded:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "no image captured")

    return Response(
        content=base64.b64decode(encoded),
        media_type="image/png",
        # The page changes constantly; never let a proxy serve a stale frame.
        headers={"Cache-Control": "no-store"},
    )


@router.websocket("/{task_id}/browser/stream")
async def browser_stream(websocket: WebSocket, task_id: uuid.UUID) -> None:
    """Live, interactive view of the task's browser.

    Frames travel one way and input the other, over a single socket:

    * **out** - CDP `Page.screencastFrame` events, pushed by Chromium when the
      page changes. No polling, no `page.screenshot()`, no contention with the
      agent's own observation lock.
    * **in** - pointer and keyboard events, applied to the same Playwright page
      through `apply_input`, which serializes them against observation.

    One browser, one page. The agent's next observation sees whatever the human
    just did, and vice versa.
    """
    container: Container = websocket.app.state.container
    await websocket.accept()

    session = await container.browser.get(str(task_id), create=False)
    if session is None or not session.is_open:
        await websocket.close(code=4404, reason="no live browser session")
        return

    loop = asyncio.get_running_loop()
    # Depth 2, dropping the oldest: a stale frame is worthless, and a slow
    # client must never make the browser loop wait.
    frames: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=2)

    def offer(data: str, metadata: dict[str, Any]) -> None:
        if frames.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                frames.get_nowait()
        frames.put_nowait({"type": "frame", "data": data, "metadata": metadata})

    def sink(data: str, metadata: dict[str, Any]) -> None:
        # Invoked on the browser loop; hop to this one before touching the queue.
        loop.call_soon_threadsafe(offer, data, metadata)

    async def pump_frames() -> None:
        while True:
            await websocket.send_json(await frames.get())

    # One recorder for the socket's lifetime; `restore()` continues the task's
    # sequence numbering so human events interleave with the agent's.
    recorder = TraceRecorder(task_id, container.session_factory)
    with contextlib.suppress(Exception):
        await recorder.restore()

    async def pump_input() -> None:
        while True:
            raw = await websocket.receive_json()
            try:
                event = BrowserInputEvent.model_validate(raw)
            except ValidationError as exc:
                await websocket.send_json({"type": "error", "detail": exc.errors()[0]["msg"]})
                continue
            await _trace_human_input(recorder, event)
            try:
                await session.apply_input(
                    event.type,
                    x=event.x,
                    y=event.y,
                    button=event.button,
                    delta_x=event.delta_x,
                    delta_y=event.delta_y,
                    text=event.text,
                    key=event.key,
                    modifiers=event.modifiers,
                )
            except BrowserError as exc:
                await websocket.send_json({"type": "error", "detail": str(exc)})

    try:
        await session.start_screencast(sink)
    except BrowserError as exc:
        await websocket.close(code=4500, reason=str(exc)[:120])
        return

    await websocket.send_json(
        {
            "type": "ready",
            "viewport_width": container.settings.browser_viewport_width,
            "viewport_height": container.settings.browser_viewport_height,
        }
    )

    outgoing = asyncio.create_task(pump_frames())
    incoming = asyncio.create_task(pump_input())
    try:
        # Either direction ending - a closed socket, a dead page - ends both.
        done, pending = await asyncio.wait(
            {outgoing, incoming}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
    except WebSocketDisconnect:  # pragma: no cover - normal client close
        pass
    finally:
        await session.stop_screencast(sink)


@router.post("/{task_id}/browser/input", response_model=BrowserInputResult)
async def browser_input(
    task_id: uuid.UUID,
    event: BrowserInputEvent,
    container: Container = Depends(get_container),
) -> BrowserInputResult:
    """Forward one human input event to the task's live page.

    Same session, same page, same browser loop as the agent - this is the user
    reaching into the browser the agent is driving, not a replica of it. The
    session proxy dispatches onto the browser loop and `apply_input` holds the
    session lock, so an event cannot interleave with an observation.
    """
    session = await container.browser.get(str(task_id), create=False)
    if session is None or not session.is_open:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no live browser session for this task")

    recorder = TraceRecorder(task_id, container.session_factory)
    with contextlib.suppress(Exception):
        await recorder.restore()
    await _trace_human_input(recorder, event)

    try:
        result = await session.apply_input(
            event.type,
            x=event.x,
            y=event.y,
            button=event.button,
            delta_x=event.delta_x,
            delta_y=event.delta_y,
            text=event.text,
            key=event.key,
            modifiers=event.modifiers,
        )
    except BrowserError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except Exception as exc:  # pragma: no cover - a page that died mid-event
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"input could not be applied: {exc}"
        ) from exc

    return BrowserInputResult(**result)


@router.post("/{task_id}/browser/close", response_model=BrowserStatus)
async def close_browser(
    task_id: uuid.UUID, container: Container = Depends(get_container)
) -> BrowserStatus:
    """Explicitly end a task's browser session.

    This is how a kept-open browser is dismissed: the user is done looking at
    the final page and closes it from the UI.
    """
    await container.browser.release(str(task_id))
    return await _browser_status(container, task_id)


# ---------------------------------------------------------------- helpers


async def _task_detail(container: Container, task_id: uuid.UUID) -> TaskDetail:
    async with container.session_factory() as session:
        task = await session.get(Task, task_id)
        if task is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"task {task_id} not found")

        artifacts = list(
            (
                await session.execute(
                    select(Artifact)
                    .where(Artifact.task_id == task_id)
                    .order_by(Artifact.created_at)
                )
            ).scalars()
        )
        pending = list(
            (
                await session.execute(
                    select(Approval).where(
                        Approval.task_id == task_id,
                        Approval.status == ApprovalStatus.PENDING.value,
                    )
                )
            ).scalars()
        )

    detail = TaskDetail.model_validate(task)
    detail.artifacts = [ArtifactResponse.model_validate(a) for a in artifacts]
    detail.pending_approvals = [ApprovalResponse.model_validate(a) for a in pending]
    return detail
