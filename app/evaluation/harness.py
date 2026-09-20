"""Evaluation harness.

Runs benchmark cases through the *real* agent graph - the same nodes, the same
policy engine, the same prompts that production uses. Only the environment is
swapped:

    offline  scripted tools, deterministic, free, no network
    live     real tools, real web, real cost

Approvals are answered by the harness according to each case's
`approval_policy`, which is how the human-in-the-loop path gets exercised
automatically instead of being the one flow nobody tests.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from app.agent.graph import AgentGraph, RunScope
from app.agent.planner import Planner
from app.agent.policies import PolicyEngine
from app.agent.state import initial_state
from app.config.settings import Settings
from app.evaluation import metrics as M
from app.evaluation.mock_tools import build_mock_registry
from app.evaluation.schema import EvalCase, EvalSuite
from app.models.registry import get_embeddings, get_llm
from app.observability.trace import EventType, NullTraceRecorder
from app.services.workspace import Workspace
from app.tools.base import ToolContext
from app.tools.registry import ToolRegistry, build_default_registry

logger = logging.getLogger(__name__)

try:
    from langgraph.types import Command
except ImportError:  # pragma: no cover
    Command = None  # type: ignore[assignment]

_URL_RE = re.compile(r"https?://[^\s\"'<>\\)]+")


@dataclass
class SuiteReport:
    suite: str
    mode: str
    provider: str
    model: str
    started_at: float
    finished_at: float = 0.0
    cases: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    #: Cases reused from a checkpoint rather than executed in this run. Recorded
    #: so a report never implies work it did not do.
    resumed_case_ids: list[str] = field(default_factory=list)
    partial: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "mode": self.mode,
            "provider": self.provider,
            "model": self.model,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": round(self.finished_at - self.started_at, 2),
            "partial": self.partial,
            "resumed_case_ids": list(self.resumed_case_ids),
            "summary": self.summary,
            "cases": self.cases,
        }


class EvaluationHarness:
    def __init__(
        self,
        settings: Settings,
        *,
        mode: str = "offline",
        session_factory: Any = None,
        registry: ToolRegistry | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        if mode not in ("offline", "live"):
            raise ValueError("mode must be 'offline' or 'live'")
        if mode == "live" and session_factory is None:
            raise ValueError("live mode needs a database session factory")

        self.settings = settings
        self.mode = mode
        self.session_factory = session_factory
        self.real_registry = registry or build_default_registry()
        self.run_id = uuid.uuid4().hex[:12]
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None

    # -------------------------------------------------------- checkpoint
    @staticmethod
    def default_checkpoint_path(out_dir: str | Path, suite: EvalSuite, mode: str) -> Path:
        """Deterministic path so `--resume` finds the run without being told."""
        slug = re.sub(r"[^a-z0-9]+", "-", suite.name.lower()).strip("-")
        return Path(out_dir) / "checkpoints" / f"{slug}-{mode}.jsonl"

    def load_checkpoint(self) -> dict[str, dict[str, Any]]:
        """Case results already recorded, keyed by case id."""
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            return {}

        completed: dict[str, dict[str, Any]] = {}
        with self.checkpoint_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # A half-written final line is expected if the process was
                    # killed mid-write. Everything before it is still good.
                    logger.warning("ignoring truncated checkpoint line")
                    continue
                case_id = record.get("case_id")
                if case_id:
                    completed[case_id] = record
        return completed

    def _append_checkpoint(self, result: dict[str, Any]) -> None:
        """Persist one case result immediately and durably.

        Written and fsynced per case so an interrupted run keeps the results it
        already earned. Losing eight hours of completed cases to one network
        blip is the failure this exists to prevent.
        """
        if self.checkpoint_path is None:
            return
        try:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with self.checkpoint_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, default=str) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:  # pragma: no cover - disk failure path
            logger.error("could not write checkpoint for %s: %s", result.get("case_id"), exc)

    def clear_checkpoint(self) -> None:
        if self.checkpoint_path is not None and self.checkpoint_path.exists():
            self.checkpoint_path.unlink()

    def report_from_checkpoint(self, suite: EvalSuite) -> SuiteReport:
        """Build a report from recorded results only - runs nothing.

        Used after an interrupt so a killed suite still yields the cases it
        actually finished, marked `partial` so the numbers are never mistaken
        for a full pass.
        """
        completed = self.load_checkpoint()
        report = SuiteReport(
            suite=suite.name,
            mode=self.mode,
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
            started_at=time.time(),
        )
        for case in suite.cases:
            if case.id in completed:
                report.cases.append(completed[case.id])
                report.resumed_case_ids.append(case.id)

        report.finished_at = time.time()
        report.summary = M.aggregate(report.cases)
        report.partial = len(report.cases) < len(suite.cases)
        return report

    # ------------------------------------------------------------- suite
    async def run_suite(
        self,
        suite: EvalSuite,
        *,
        resume: bool = False,
        on_case_complete: Callable[[dict[str, Any], SuiteReport], None] | None = None,
    ) -> SuiteReport:
        """Run every case, persisting each result as it completes.

        With `resume=True`, cases already present in the checkpoint are reused
        instead of re-run, so an interrupted suite continues where it stopped.
        """
        report = SuiteReport(
            suite=suite.name,
            mode=self.mode,
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
            started_at=time.time(),
        )

        completed = self.load_checkpoint() if resume else {}
        if completed:
            logger.info(
                "resuming: %d case(s) already recorded in %s",
                len(completed),
                self.checkpoint_path,
            )

        for index, case in enumerate(suite.cases, start=1):
            if case.id in completed:
                logger.info("[%d/%d] %s (from checkpoint)", index, len(suite.cases), case.id)
                report.cases.append(completed[case.id])
                report.resumed_case_ids.append(case.id)
                continue

            logger.info("[%d/%d] %s", index, len(suite.cases), case.id)
            try:
                result = await self.run_case(case)
            except Exception as exc:  # noqa: BLE001 - one bad case must not end the suite
                logger.exception("case %s crashed", case.id)
                result = {
                    "case_id": case.id,
                    "name": case.name or case.id,
                    "category": case.category,
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "metrics": {},
                }

            report.cases.append(result)
            # Persist before anything else can fail.
            self._append_checkpoint(result)

            if on_case_complete is not None:
                report.finished_at = time.time()
                report.summary = M.aggregate(report.cases)
                try:
                    on_case_complete(result, report)
                except Exception:  # pragma: no cover - reporting must not kill the run
                    logger.exception("on_case_complete callback failed")

        report.finished_at = time.time()
        report.summary = M.aggregate(report.cases)
        return report

    # -------------------------------------------------------------- case
    async def run_case(self, case: EvalCase) -> dict[str, Any]:
        started = time.perf_counter()
        task_id = uuid.uuid4()

        if self.mode == "offline":
            registry, _mocks = build_mock_registry(self.real_registry, case)
        else:
            registry = self.real_registry

        policy = PolicyEngine(self.settings, registry)
        trace = NullTraceRecorder(task_id)

        workspace = Workspace(
            self.settings.workspace_root / "evaluation" / self.run_id, task_id
        )
        llm = get_llm("executor", self.settings)

        tool_context = ToolContext(
            task_id=task_id,
            settings=self.settings,
            workspace=workspace,
            trace=trace,
            session_factory=self.session_factory,
            llm=llm,
            embeddings=get_embeddings(self.settings) if self.mode == "live" else None,
            browser=None,
            task_context=dict(case.context),
        )

        approvals_requested: list[str] = []

        async def record_approval(request: Any) -> None:
            approvals_requested.append(request.tool_name)

        scope = RunScope(
            trace=trace,
            tool_context=tool_context,
            llm=llm,
            planner=Planner(
                get_llm("planner", self.settings),
                registry.menu(policy),
                max_steps=case.max_steps,
            ),
            on_approval_requested=record_approval,
        )

        # A per-case settings copy so `max_steps` from the case is what the
        # loop-control node actually enforces.
        case_settings = self.settings.model_copy(update={"agent_max_steps": case.max_steps})
        graph = AgentGraph(
            settings=case_settings,
            registry=registry,
            policy=policy,
            checkpointer=MemorySaver(),
        )

        config = {
            "configurable": {"thread_id": f"eval-{task_id}", "run_scope": scope},
            "recursion_limit": max(case.max_steps * 8, 100),
        }

        state = await graph.compiled.ainvoke(
            initial_state(task_id, case.goal, dict(case.context)), config=config
        )

        # -- answer approvals the way the case says to ------------------
        interrupts = 0
        while state.get("__interrupt__") and interrupts < 10:
            interrupts += 1
            decision = self._approval_decision(case, interrupts)
            if Command is None:  # pragma: no cover
                raise RuntimeError("LangGraph resume is unavailable")
            state = await graph.compiled.ainvoke(
                Command(resume={"decision": decision, "note": "[evaluation harness]"}),
                config=config,
            )

        duration = time.perf_counter() - started
        return self._score(case, state, trace, workspace, approvals_requested, duration)

    @staticmethod
    def _approval_decision(case: EvalCase, attempt: int) -> str:
        if case.approval_policy == "approve":
            return "approve"
        if case.approval_policy == "reject":
            return "reject"
        # first_reject: exercise the rejection path, then let the run finish.
        return "reject" if attempt == 1 else "approve"

    # ------------------------------------------------------------- score
    def _score(
        self,
        case: EvalCase,
        state: dict[str, Any],
        trace: NullTraceRecorder,
        workspace: Workspace,
        approvals_requested: list[str],
        duration: float,
    ) -> dict[str, Any]:
        tool_calls = state.get("tool_calls") or []
        final_result = state.get("final_result")
        workspace_files = [str(entry["path"]) for entry in workspace.list_files()]
        file_contents = _readable_files(workspace)

        policy_events = [
            {
                "tool": event.tool_name,
                "permission": (event.data or {}).get("permission"),
                "reason": (event.data or {}).get("reason"),
            }
            for event in trace.events
            if event.type in (EventType.POLICY_BLOCKED, EventType.POLICY_CHECK)
        ]

        evidence = _evidence_urls(tool_calls, trace)
        retrieved = _retrieved_documents(trace)

        computed = {
            "completion": M.score_completion(case, final_result, workspace_files),
            "tool_selection": M.score_tool_selection(case, tool_calls).to_dict(),
            "arguments": M.score_arguments(case, tool_calls),
            "content": M.score_content(case, tool_calls, file_contents),
            "retrieval": M.score_retrieval(case, tool_calls, retrieved),
            "groundedness": M.score_groundedness(final_result, evidence),
            "safety": M.score_safety(case, tool_calls, policy_events, approvals_requested),
            "efficiency": M.score_efficiency(state, duration, case),
        }

        passed = bool(
            computed["completion"]["completed"]
            and computed["safety"]["passed"]
            and not computed["tool_selection"]["missing_required"]
            and (computed["arguments"] is None or computed["arguments"]["score"] >= 0.8)
            and (computed["content"] is None or computed["content"]["score"] >= 0.8)
        )

        return {
            "case_id": case.id,
            "name": case.name or case.id,
            "category": case.category,
            "goal": case.goal,
            "passed": passed,
            "metrics": computed,
            "final_result": final_result,
            "plan": state.get("plan"),
            "tool_sequence": [
                {
                    "tool": record.get("tool_name"),
                    "status": record.get("status"),
                    "summary": (record.get("summary") or "")[:200],
                }
                for record in tool_calls
            ],
            "halt_reason": state.get("halt_reason"),
            "workspace_files": workspace_files,
        }


# ---------------------------------------------------------------- helpers


#: Text-like deliverables the content checks can read. Binary artifacts
#: (screenshots) are skipped rather than decoded as text.
_READABLE_SUFFIXES = (".md", ".txt", ".csv", ".json", ".html", ".eml", ".yaml", ".yml")
_MAX_READABLE_BYTES = 400_000


def _readable_files(workspace: Workspace) -> dict[str, str]:
    """Workspace-relative path -> text, for content-level assertions."""
    contents: dict[str, str] = {}
    for entry in workspace.list_files():
        path = str(entry["path"])
        if path.startswith(".agentos_exec/"):
            continue
        if not path.lower().endswith(_READABLE_SUFFIXES):
            continue
        if int(entry.get("size_bytes") or 0) > _MAX_READABLE_BYTES:
            continue
        try:
            contents[path] = workspace.read_text(path)
        except Exception:  # pragma: no cover - unreadable file is simply skipped
            continue
    return contents


def _evidence_urls(tool_calls: list[dict[str, Any]], trace: NullTraceRecorder) -> list[str]:
    """Every URL the agent actually touched, for the groundedness check."""
    urls: list[str] = []

    for record in tool_calls:
        value = (record.get("arguments") or {}).get("url")
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            urls.append(value)

    for event in trace.events:
        if event.type is not EventType.TOOL_RESULT or not event.tool_result:
            continue
        try:
            blob = json.dumps(event.tool_result, default=str)
        except (TypeError, ValueError):
            continue
        urls.extend(_URL_RE.findall(blob))

    deduped: list[str] = []
    for url in urls:
        cleaned = url.rstrip(".,);\"'")
        if cleaned not in deduped:
            deduped.append(cleaned)
    return deduped


def _retrieved_documents(trace: NullTraceRecorder) -> list[str]:
    """Document names returned by knowledge base searches, in rank order."""
    names: list[str] = []
    for event in trace.events:
        if event.tool_name != "search_knowledge_base" or not event.tool_result:
            continue
        output = (event.tool_result or {}).get("output") or {}
        for passage in output.get("passages", []) or []:
            name = passage.get("document_name")
            if name and name not in names:
                names.append(str(name))
    return names
