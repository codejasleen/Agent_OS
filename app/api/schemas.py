"""Request and response models for the HTTP API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------- requests


class CreateTaskRequest(BaseModel):
    goal: str = Field(min_length=3, max_length=8000, description="What the agent should do.")
    context: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional structured input the task needs - prospect details, form "
            "field values, constraints."
        ),
    )
    start: bool = Field(default=True, description="Begin execution immediately.")

    @field_validator("goal")
    @classmethod
    def _strip(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("goal must not be empty")
        return stripped


class ApprovalDecisionRequest(BaseModel):
    approval_id: uuid.UUID
    note: str = Field(default="", max_length=2000)
    decided_by: str | None = None


class ApproveRequest(ApprovalDecisionRequest):
    edited_arguments: dict[str, Any] | None = Field(
        default=None,
        description="Replace the agent's arguments before executing. Optional.",
    )


# -------------------------------------------------------------- responses


class ArtifactResponse(BaseModel):
    id: uuid.UUID
    kind: str
    name: str
    relative_path: str | None
    mime_type: str | None
    size_bytes: int | None
    description: str
    created_at: datetime

    model_config = {"from_attributes": True}


class ApprovalResponse(BaseModel):
    id: uuid.UUID
    task_id: uuid.UUID
    tool_name: str
    tool_args: dict[str, Any]
    reason: str
    risk: str
    preview: dict[str, Any] | None
    status: str
    decision_note: str | None
    requested_at: datetime
    decided_at: datetime | None

    model_config = {"from_attributes": True}


class TaskSummary(BaseModel):
    id: uuid.UUID
    goal: str
    status: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    llm_provider: str | None
    llm_model: str | None
    stats: dict[str, Any] = Field(default_factory=dict)

    model_config = {"from_attributes": True}


class TaskDetail(TaskSummary):
    understanding: dict[str, Any] | None = None
    plan: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ArtifactResponse] = Field(default_factory=list)
    pending_approvals: list[ApprovalResponse] = Field(default_factory=list)


class TraceEventResponse(BaseModel):
    seq: int
    ts: datetime
    type: str
    node: str | None
    level: str
    message: str
    tool_name: str | None
    tool_args: dict[str, Any] | None
    tool_result: dict[str, Any] | None
    reasoning: str | None
    data: dict[str, Any] | None
    error: dict[str, Any] | None
    step_index: int | None
    attempt: int
    latency_ms: int | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None

    model_config = {"from_attributes": True}


class TraceResponse(BaseModel):
    task_id: uuid.UUID
    status: str
    events: list[TraceEventResponse]
    totals: dict[str, Any] = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    id: uuid.UUID
    filename: str
    title: str
    collection: str
    mime_type: str | None
    size_bytes: int
    status: str
    error: str | None
    num_chunks: int
    char_count: int
    created_at: datetime

    model_config = {"from_attributes": True}


class ToolInfo(BaseModel):
    name: str
    category: str
    description: str
    permission: str
    risk: str
    side_effect: bool
    parameters: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    version: str
    provider: str
    model: str
    embedding_provider: str
    database: str
    checkpointer: str
    tools: int
    active_tasks: int
    browser_sessions: int


class BrowserInputEvent(BaseModel):
    """One human input event forwarded to the task's live page.

    Coordinates are viewport CSS pixels, the same space the screenshot is
    captured in, so the panel maps a click on the image directly onto the page.
    """

    type: Literal["click", "dblclick", "move", "wheel", "type", "key"]
    x: float | None = None
    y: float | None = None
    button: Literal["left", "middle", "right"] = "left"
    delta_x: float = 0.0
    delta_y: float = 0.0
    text: str = Field(default="", max_length=2000)
    key: str = Field(default="", max_length=32)
    modifiers: list[Literal["Alt", "Control", "Meta", "Shift"]] = Field(default_factory=list)

    @field_validator("text", "key")
    @classmethod
    def _no_control_characters(cls, value: str) -> str:
        # Typed text reaches the page verbatim; newlines belong in a `key`
        # event ("Enter"), not smuggled through a text payload.
        return "".join(ch for ch in value if ch == "\t" or ch >= " ")


class BrowserInputResult(BaseModel):
    applied: str
    url: str = ""
    scroll_y: int = 0


class BrowserStatus(BaseModel):
    """State of one task's browser session, for the live view."""

    open: bool
    url: str = ""
    title: str = ""
    #: True when a finished task's browser is being held open on purpose, so the
    #: UI can say so rather than looking like it failed to clean up.
    keep_open: bool = False
    headless: bool = True
    #: Viewport size the screenshot is captured at, and therefore the
    #: coordinate space the panel maps its input events into.
    viewport_width: int = 0
    viewport_height: int = 0
