"""Agent state.

Two layers, on purpose:

* **Pydantic models** (`Plan`, `TaskUnderstanding`, `ToolCallRecord`, ...) are
  the typed vocabulary the rest of the code reasons about.
* **`AgentState`**, a plain `TypedDict` of JSON-serializable values, is what
  LangGraph checkpoints. Keeping the checkpointed state free of rich objects is
  what makes "crash halfway through and resume" actually work rather than
  failing on deserialization.

The conversation lives in the state too, which is what lets a resumed task pick
up mid-thought instead of restarting from the goal.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import Enum
from typing import Any, TypedDict

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(UTC)


# ------------------------------------------------------------------ enums


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED)


class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EDITED = "edited"


# ----------------------------------------------------------- understanding


class TaskUnderstanding(BaseModel):
    """What the agent believes it has been asked to do."""

    objective: str = Field(description="The goal restated precisely.")
    deliverables: list[str] = Field(
        default_factory=list, description="Concrete outputs that must exist when done."
    )
    success_criteria: list[str] = Field(
        default_factory=list, description="Checkable conditions for completion."
    )
    required_information: list[str] = Field(
        default_factory=list, description="Facts that must be gathered."
    )
    constraints: list[str] = Field(default_factory=list)
    likely_tools: list[str] = Field(
        default_factory=list, description="Tools expected to be needed."
    )
    needs_clarification: bool = False
    clarifying_question: str | None = None


# -------------------------------------------------------------------- plan


class PlanStep(BaseModel):
    id: int
    description: str
    #: Non-binding hint; the agent still selects the tool at execution time.
    tool_hint: str | None = None
    status: StepStatus = StepStatus.PENDING
    depends_on: list[int] = Field(default_factory=list)
    notes: str = ""
    attempts: int = 0

    @property
    def open(self) -> bool:
        return self.status in (StepStatus.PENDING, StepStatus.IN_PROGRESS)


class Plan(BaseModel):
    steps: list[PlanStep] = Field(default_factory=list)
    version: int = 1
    rationale: str = ""
    created_at: datetime = Field(default_factory=_now)

    @property
    def completed(self) -> list[PlanStep]:
        return [s for s in self.steps if s.status is StepStatus.DONE]

    @property
    def pending(self) -> list[PlanStep]:
        return [s for s in self.steps if s.open]

    @property
    def is_complete(self) -> bool:
        return bool(self.steps) and not self.pending

    def next_step(self) -> PlanStep | None:
        """First open step whose dependencies are satisfied."""
        done = {s.id for s in self.steps if s.status is StepStatus.DONE}
        for step in self.steps:
            if step.open and all(dep in done for dep in step.depends_on):
                return step
        return next(iter(self.pending), None)

    def get(self, step_id: int) -> PlanStep | None:
        return next((s for s in self.steps if s.id == step_id), None)

    def render(self) -> str:
        marks = {
            StepStatus.DONE: "[x]",
            StepStatus.IN_PROGRESS: "[~]",
            StepStatus.FAILED: "[!]",
            StepStatus.SKIPPED: "[-]",
            StepStatus.PENDING: "[ ]",
        }
        lines = []
        for step in self.steps:
            line = f"{marks[step.status]} {step.id}. {step.description}"
            if step.notes:
                line += f"  ({step.notes})"
            lines.append(line)
        return "\n".join(lines)


class PlanDraft(BaseModel):
    """LLM-facing plan shape: no status fields for the model to get wrong."""

    rationale: str = Field(default="", description="Why this plan, in one or two sentences.")
    steps: list[str] = Field(description="Ordered, concrete steps.")
    tool_hints: list[str] = Field(
        default_factory=list,
        description="Optional tool name per step, same order. Use '' where unsure.",
    )

    def to_plan(self, version: int = 1) -> Plan:
        hints = list(self.tool_hints) + [""] * max(0, len(self.steps) - len(self.tool_hints))
        return Plan(
            version=version,
            rationale=self.rationale,
            steps=[
                PlanStep(id=index, description=text, tool_hint=hints[index - 1] or None)
                for index, text in enumerate(self.steps, start=1)
            ],
        )


# ------------------------------------------------------------- decisions


class ActionDecision(BaseModel):
    """The agent's choice of what to do next."""

    kind: str = Field(default="tool", description="'tool' or 'finish'")
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    reasoning: str = Field(default="", description="Why this action, now.")
    step_id: int | None = None


class ToolCallRecord(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    step_id: int | None = None
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""
    status: str = "ok"
    summary: str = ""
    error_code: str | None = None
    error_message: str | None = None
    duration_ms: int = 0
    attempts: int = 1
    at: datetime = Field(default_factory=_now)


class ApprovalRequest(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    risk: str = "medium"
    preview: dict[str, Any] = Field(default_factory=dict)
    step_id: int | None = None
    requested_at: datetime = Field(default_factory=_now)


class ApprovalDecision(BaseModel):
    approval_id: str
    decision: str = Field(description="'approve' | 'reject' | 'edit'")
    edited_arguments: dict[str, Any] | None = None
    note: str = ""
    decided_by: str | None = None


class FinalResult(BaseModel):
    success: bool = True
    summary: str = ""
    deliverables: list[str] = Field(default_factory=list)
    actions_taken: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(
        default_factory=list, description="What was not achieved, stated plainly."
    )
    unmet_criteria: list[str] = Field(default_factory=list)


class ResultValidation(BaseModel):
    """Self-check before declaring a task complete."""

    goal_achieved: bool
    reasoning: str = ""
    unmet_criteria: list[str] = Field(default_factory=list)
    missing_work: list[str] = Field(
        default_factory=list, description="Steps still needed, if not achieved."
    )


# ------------------------------------------------------------ graph state


class AgentState(TypedDict, total=False):
    """LangGraph channel state. Every value must be JSON-serializable."""

    task_id: str
    goal: str
    task_context: dict[str, Any]

    understanding: dict[str, Any] | None
    plan: dict[str, Any] | None

    #: Serialized `Message` objects - the working conversation.
    messages: list[dict[str, Any]]
    #: Rolling summary of trimmed-away history.
    progress_notes: list[str]

    tool_calls: list[dict[str, Any]]
    artifacts: list[dict[str, Any]]
    errors: list[dict[str, Any]]

    pending_action: dict[str, Any] | None
    pending_approval: dict[str, Any] | None
    approval_decision: dict[str, Any] | None
    #: Result of the action just executed, consumed by the observe node.
    last_result: dict[str, Any] | None
    #: Screenshots from the last result, fed to the model as a follow-up turn.
    result_images: list[dict[str, Any]]
    #: Set when the policy engine refused the chosen action.
    policy_refusal: str | None

    status: str
    final_result: dict[str, Any] | None
    validation: dict[str, Any] | None

    step_count: int
    replan_count: int
    consecutive_failures: int
    needs_replan: bool
    finished: bool
    halt_reason: str | None

    usage: dict[str, Any]


def initial_state(
    task_id: uuid.UUID | str, goal: str, task_context: dict[str, Any] | None = None
) -> AgentState:
    return AgentState(
        task_id=str(task_id),
        goal=goal,
        task_context=task_context or {},
        understanding=None,
        plan=None,
        messages=[],
        progress_notes=[],
        tool_calls=[],
        artifacts=[],
        errors=[],
        pending_action=None,
        pending_approval=None,
        approval_decision=None,
        last_result=None,
        result_images=[],
        policy_refusal=None,
        status=TaskStatus.PENDING.value,
        final_result=None,
        validation=None,
        step_count=0,
        replan_count=0,
        consecutive_failures=0,
        needs_replan=False,
        finished=False,
        halt_reason=None,
        usage={"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "calls": 0},
    )


# ------------------------------------------------------- (de)serialisation


def load_plan(state: AgentState) -> Plan | None:
    raw = state.get("plan")
    return Plan.model_validate(raw) if raw else None


def store_plan(plan: Plan) -> dict[str, Any]:
    return plan.model_dump(mode="json")


def load_understanding(state: AgentState) -> TaskUnderstanding | None:
    raw = state.get("understanding")
    return TaskUnderstanding.model_validate(raw) if raw else None


def add_usage(state: AgentState, usage: Any) -> dict[str, Any]:
    current = dict(state.get("usage") or {})
    return {
        "input_tokens": current.get("input_tokens", 0) + getattr(usage, "input_tokens", 0),
        "output_tokens": current.get("output_tokens", 0) + getattr(usage, "output_tokens", 0),
        "cost_usd": round(current.get("cost_usd", 0.0) + getattr(usage, "cost_usd", 0.0), 8),
        "calls": current.get("calls", 0) + max(getattr(usage, "calls", 0), 1),
    }
