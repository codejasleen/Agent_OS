"""Task lifecycle: create, run, pause for approval, resume, report.

This is the seam between HTTP and the agent. The API never touches the graph
directly; it creates a task, asks the runner to start it, and later delivers an
approval decision. Everything else - background execution, checkpoint resume,
artifact persistence, browser cleanup - lives here.

The pause/resume path is the part that has to be right. When the graph hits an
approval it interrupts, LangGraph persists the checkpoint, and this runner
writes an `Approval` row and returns. The Python task ends. Approving later
starts a *new* execution that resumes from the saved checkpoint - which is why
the API process can restart in between and nothing is lost.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.agent.graph import AgentGraph, RunScope
from app.agent.planner import Planner
from app.agent.policies import PolicyEngine
from app.agent.state import (
    ApprovalRequest,
    ApprovalStatus,
    TaskStatus,
    initial_state,
)
from app.config.settings import Settings
from app.db.models import Approval, Artifact, Task
from app.models.registry import get_embeddings, get_llm
from app.observability.trace import EventType, TraceRecorder
from app.services.workspace import Workspace
from app.tools.base import ToolContext
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

try:
    from langgraph.types import Command
except ImportError:  # pragma: no cover
    Command = None  # type: ignore[assignment]


class TaskNotFound(Exception):
    pass


class InvalidTaskState(Exception):
    pass


class TaskRunner:
    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: async_sessionmaker[Any],
        registry: ToolRegistry,
        policy: PolicyEngine,
        browser_manager: Any = None,
        checkpointer: Any = None,
    ) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self.registry = registry
        self.policy = policy
        self.browser_manager = browser_manager
        self.graph = AgentGraph(
            settings=settings,
            registry=registry,
            policy=policy,
            checkpointer=checkpointer,
        )
        self._running: dict[str, asyncio.Task[None]] = {}

    # ------------------------------------------------------------- create
    async def create_task(
        self,
        goal: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> Task:
        task = Task(
            id=uuid.uuid4(),
            goal=goal.strip(),
            status=TaskStatus.PENDING.value,
            thread_id=uuid.uuid4().hex,
            context=context or {},
            llm_provider=self.settings.llm_provider,
            llm_model=self.settings.llm_model,
            stats={},
        )
        async with self.session_factory() as session:
            session.add(task)
            await session.commit()
            await session.refresh(task)

        recorder = TraceRecorder(task.id, self.session_factory)
        await recorder.emit(
            EventType.TASK_CREATED,
            message=goal.strip()[:400],
            data={"provider": self.settings.llm_provider, "model": self.settings.llm_model},
        )
        return task

    # -------------------------------------------------------------- start
    async def start(self, task_id: uuid.UUID) -> None:
        """Launch a task in the background. Returns as soon as it is scheduled."""
        key = str(task_id)
        if key in self._running and not self._running[key].done():
            raise InvalidTaskState(f"task {task_id} is already running")

        task = await self._get_task(task_id)
        if TaskStatus(task.status).terminal:
            raise InvalidTaskState(f"task {task_id} already finished ({task.status})")

        runner_task = asyncio.create_task(self._execute(task_id, resume=None))
        self._running[key] = runner_task
        runner_task.add_done_callback(lambda _: self._running.pop(key, None))

    # ------------------------------------------------------------ approve
    async def resolve_approval(
        self,
        task_id: uuid.UUID,
        approval_id: uuid.UUID,
        *,
        decision: str,
        edited_arguments: dict[str, Any] | None = None,
        note: str = "",
        decided_by: str | None = None,
    ) -> Approval:
        """Record a human decision and resume the paused task."""
        if decision not in ("approve", "reject", "edit"):
            raise InvalidTaskState(f"unknown decision {decision!r}")

        async with self.session_factory() as session:
            approval = await session.get(Approval, approval_id)
            if approval is None or approval.task_id != task_id:
                raise TaskNotFound(f"approval {approval_id} not found for task {task_id}")
            if approval.status != ApprovalStatus.PENDING.value:
                raise InvalidTaskState(
                    f"approval {approval_id} was already {approval.status}"
                )

            approval.status = {
                "approve": ApprovalStatus.APPROVED,
                "edit": ApprovalStatus.EDITED,
                "reject": ApprovalStatus.REJECTED,
            }[decision].value
            approval.decision_note = note
            approval.edited_args = edited_arguments
            approval.decided_by = decided_by
            approval.decided_at = datetime.now(UTC)
            await session.commit()
            await session.refresh(approval)

        if Command is None:  # pragma: no cover
            raise RuntimeError("LangGraph interrupt/resume is unavailable")

        resume_payload = {
            "decision": decision,
            "note": note,
            "edited_arguments": edited_arguments if decision == "edit" else None,
        }

        key = str(task_id)
        runner_task = asyncio.create_task(
            self._execute(task_id, resume=Command(resume=resume_payload))
        )
        self._running[key] = runner_task
        runner_task.add_done_callback(lambda _: self._running.pop(key, None))

        return approval

    # ------------------------------------------------------------- cancel
    async def cancel(self, task_id: uuid.UUID) -> None:
        key = str(task_id)
        running = self._running.get(key)
        if running is not None and not running.done():
            running.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await running

        async with self.session_factory() as session:
            task = await session.get(Task, task_id)
            if task is not None and not TaskStatus(task.status).terminal:
                task.status = TaskStatus.CANCELLED.value
                task.finished_at = datetime.now(UTC)
                await session.commit()

        recorder = TraceRecorder(task_id, self.session_factory)
        await recorder.restore()
        await recorder.emit(EventType.TASK_CANCELLED, message="Task cancelled by the user")
        await self._release_browser(task_id)

    # ------------------------------------------------------------ execute
    async def _execute(self, task_id: uuid.UUID, *, resume: Any) -> None:
        task = await self._get_task(task_id)

        recorder = TraceRecorder(task_id, self.session_factory)
        await recorder.restore()

        workspace = Workspace(self.settings.workspace_root, task_id)
        llm = get_llm("executor", self.settings)
        planner_llm = get_llm("planner", self.settings)

        tool_context = ToolContext(
            task_id=task_id,
            settings=self.settings,
            workspace=workspace,
            trace=recorder,
            session_factory=self.session_factory,
            llm=llm,
            embeddings=get_embeddings(self.settings),
            browser=self.browser_manager,
            task_context=dict(task.context or {}),
        )

        scope = RunScope(
            trace=recorder,
            tool_context=tool_context,
            llm=llm,
            planner=Planner(
                planner_llm,
                self.registry.menu(self.policy),
                max_steps=self.settings.agent_max_steps,
            ),
            on_approval_requested=lambda request: self._persist_approval(task_id, request),
        )

        config = {
            "configurable": {"thread_id": task.thread_id, "run_scope": scope},
            "recursion_limit": max(self.settings.agent_max_steps * 8, 100),
        }

        await self._mark_running(task_id, resuming=resume is not None)
        await recorder.emit(
            EventType.TASK_STARTED if resume is None else EventType.LOG,
            message="Task started" if resume is None else "Resuming after approval",
        )

        try:
            payload = resume if resume is not None else initial_state(
                task_id, task.goal, dict(task.context or {})
            )
            final_state = await self.graph.compiled.ainvoke(payload, config=config)

        except asyncio.CancelledError:
            await recorder.emit(
                EventType.TASK_CANCELLED, level="warning", message="Execution cancelled"
            )
            raise
        except Exception as exc:  # noqa: BLE001 - an agent crash must be reported, not lost
            logger.exception("task %s crashed", task_id)
            await recorder.emit(
                EventType.TASK_FAILED,
                level="error",
                message=f"Task crashed: {type(exc).__name__}: {exc}",
                error={"type": type(exc).__name__, "message": str(exc)},
            )
            await self._finish_task(
                task_id,
                status=TaskStatus.FAILED,
                error=f"{type(exc).__name__}: {exc}",
                result={
                    "success": False,
                    "summary": f"The task failed with an unexpected error: {exc}",
                    "limitations": ["Execution did not complete."],
                },
                usage={},
            )
            await self._release_browser(task_id)
            return

        # An interrupt surfaces as `__interrupt__` on the returned state.
        if final_state.get("__interrupt__"):
            await self._pause_for_approval(task_id, final_state)
            return

        await self._persist_artifacts(task_id, final_state.get("artifacts") or [])
        status = TaskStatus(final_state.get("status", TaskStatus.COMPLETED.value))
        await self._finish_task(
            task_id,
            status=status,
            error=None,
            result=final_state.get("final_result"),
            usage=final_state.get("usage") or {},
            understanding=final_state.get("understanding"),
            plan=final_state.get("plan"),
            extra_stats={
                "steps": final_state.get("step_count", 0),
                "tool_calls": len(final_state.get("tool_calls") or []),
                "replans": final_state.get("replan_count", 0),
                "errors": len(final_state.get("errors") or []),
                "halt_reason": final_state.get("halt_reason"),
            },
        )
        await self._release_browser(task_id, completed=status is TaskStatus.COMPLETED)

    # ------------------------------------------------------------ helpers
    async def _pause_for_approval(self, task_id: uuid.UUID, state: dict[str, Any]) -> None:
        async with self.session_factory() as session:
            task = await session.get(Task, task_id)
            if task is not None:
                task.status = TaskStatus.AWAITING_APPROVAL.value
                await session.commit()

        recorder = TraceRecorder(task_id, self.session_factory)
        await recorder.restore()
        await recorder.emit(
            EventType.TASK_PAUSED,
            level="warning",
            message="Task paused awaiting human approval",
        )

    async def _persist_approval(self, task_id: uuid.UUID, request: ApprovalRequest) -> None:
        """Upsert the approval row.

        The approval node re-executes when the graph resumes, so this must be
        idempotent - hence the deterministic request id and the existence check.
        """
        async with self.session_factory() as session:
            approval_id = uuid.UUID(request.id)
            existing = await session.get(Approval, approval_id)
            if existing is not None:
                return
            session.add(
                Approval(
                    id=approval_id,
                    task_id=task_id,
                    tool_name=request.tool_name,
                    tool_args=request.arguments,
                    reason=request.reason,
                    risk=request.risk,
                    preview=request.preview,
                    status=ApprovalStatus.PENDING.value,
                )
            )
            await session.commit()

    async def _persist_artifacts(
        self, task_id: uuid.UUID, artifacts: list[dict[str, Any]]
    ) -> None:
        if not artifacts:
            return
        async with self.session_factory() as session:
            existing = await session.execute(
                select(Artifact.relative_path, Artifact.name).where(
                    Artifact.task_id == task_id
                )
            )
            seen = {(row[0], row[1]) for row in existing}
            for item in artifacts:
                key = (item.get("relative_path"), item.get("name"))
                if key in seen:
                    continue
                seen.add(key)
                session.add(
                    Artifact(
                        task_id=task_id,
                        kind=item.get("kind", "file"),
                        name=str(item.get("name", "artifact")),
                        relative_path=item.get("relative_path"),
                        mime_type=item.get("mime_type"),
                        size_bytes=item.get("size_bytes"),
                        description=item.get("description", "") or "",
                        data=item.get("data"),
                    )
                )
            await session.commit()

    async def _mark_running(self, task_id: uuid.UUID, *, resuming: bool) -> None:
        async with self.session_factory() as session:
            task = await session.get(Task, task_id)
            if task is None:
                return
            task.status = TaskStatus.RUNNING.value
            if task.started_at is None and not resuming:
                task.started_at = datetime.now(UTC)
            await session.commit()

    async def _finish_task(
        self,
        task_id: uuid.UUID,
        *,
        status: TaskStatus,
        error: str | None,
        result: dict[str, Any] | None,
        usage: dict[str, Any],
        understanding: dict[str, Any] | None = None,
        plan: dict[str, Any] | None = None,
        extra_stats: dict[str, Any] | None = None,
    ) -> None:
        async with self.session_factory() as session:
            task = await session.get(Task, task_id)
            if task is None:
                return
            task.status = status.value
            task.error = error
            task.result = result
            task.finished_at = datetime.now(UTC)
            if understanding is not None:
                task.understanding = understanding
            if plan is not None:
                task.plan = plan

            duration = None
            if task.started_at is not None:
                duration = (task.finished_at - task.started_at).total_seconds()

            task.stats = {
                **(task.stats or {}),
                **(extra_stats or {}),
                "usage": usage,
                "duration_s": round(duration, 2) if duration is not None else None,
            }
            await session.commit()

    @property
    def keeps_browser_open(self) -> bool:
        """Whether a successful run should leave its browser session alive.

        Independent of `browser_headless`. The dashboard's browser panel renders
        the session from server-side screenshots, so a headless browser is still
        visible to the user - holding one open is what keeps the final page on
        screen after the task reports done.
        """
        return bool(getattr(self.settings, "browser_keep_open", False))

    async def _release_browser(self, task_id: uuid.UUID, *, completed: bool = False) -> None:
        """Tear down the task's browser session.

        `completed=True` marks the one path that may be skipped: a run that
        finished successfully. Cancellation, crashes and every other exit still
        release immediately, so background execution is unchanged.
        """
        if self.browser_manager is None:
            return
        if completed and self.keeps_browser_open:
            logger.info(
                "task %s finished; leaving the browser open (BROWSER_KEEP_OPEN)", task_id
            )
            return
        with contextlib.suppress(Exception):
            await self.browser_manager.release(str(task_id))

    async def _get_task(self, task_id: uuid.UUID) -> Task:
        async with self.session_factory() as session:
            task = await session.get(Task, task_id)
            if task is None:
                raise TaskNotFound(f"task {task_id} not found")
            return task

    # --------------------------------------------------------------- misc
    @property
    def active_tasks(self) -> list[str]:
        return [key for key, task in self._running.items() if not task.done()]

    async def shutdown(self) -> None:
        for task in list(self._running.values()):
            task.cancel()
        for task in list(self._running.values()):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._running.clear()
