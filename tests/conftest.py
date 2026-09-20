"""Shared test fixtures.

The important piece here is `ScriptedLLM`: a real `LLMClient` implementation
that returns a predetermined sequence of responses. It lets the entire agent
loop - planning, tool selection, policy enforcement, approval interrupt and
resume, failure recovery, validation - be tested deterministically and without
a network call or an API key.

Everything below the model boundary is the production code path. Only the model
is substituted.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from app.config.settings import Settings
from app.models.base import (
    LLMClient,
    LLMError,
    LLMErrorKind,
    LLMResponse,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)
from app.observability.trace import NullTraceRecorder
from app.services.workspace import Workspace
from app.tools.base import ToolContext

# A superset payload: every field any of our structured models needs. Pydantic
# ignores the extras, so this one object validates as PlanDraft, ResultValidation,
# FinalResult or TaskUnderstanding.
_UNIVERSAL_PAYLOAD: dict[str, Any] = {
    "objective": "finish",
    "deliverables": [],
    "success_criteria": [],
    "required_information": [],
    "constraints": [],
    "likely_tools": [],
    "needs_clarification": False,
    "clarifying_question": None,
    "rationale": "script exhausted",
    "steps": ["finish"],
    "tool_hints": [],
    "goal_achieved": True,
    "reasoning": "script exhausted",
    "unmet_criteria": [],
    "missing_work": [],
    "success": True,
    "summary": "script exhausted",
    "actions_taken": [],
    "sources": [],
    "limitations": [],
}


# ------------------------------------------------------------- scripted LLM


class ScriptedLLM(LLMClient):
    """An `LLMClient` that replays a fixed script.

    Script entries are either:
      * ``{"text": "..."}``                       - a plain text reply
      * ``{"json": {...}}``                       - a structured reply
      * ``{"tool": "name", "args": {...}}``       - a tool call
      * ``{"error": LLMError(...)}``              - raise, to test recovery
    """

    provider = "scripted"
    supports_native_json_schema = True

    def __init__(self, script: list[dict[str, Any]], **kwargs: Any) -> None:
        super().__init__(model="scripted-1", max_retries=0, **kwargs)
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        #: Fallback used once the script runs out, so a longer-than-expected
        #: run terminates instead of hanging.
        self.exhausted_reply = "I have completed the objective."
        self.exhausted_count = 0

    async def _chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None,
        tool_choice: Any,
        json_schema: dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": messages,
                "tool_names": [t.name for t in tools or []],
                "json_schema": json_schema,
            }
        )

        if self.script:
            entry = self.script.pop(0)
        else:
            self.exhausted_count += 1
            # Once the script runs out, keep answering *validly*. A structured
            # call gets a payload that satisfies any of our schemas; a free
            # call gets a "finished" reply. This keeps a test failure pointing
            # at the behaviour under test rather than at script exhaustion.
            entry = {"json": _UNIVERSAL_PAYLOAD} if json_schema else {
                "text": self.exhausted_reply
            }

        if "error" in entry:
            raise entry["error"]

        usage = Usage(input_tokens=100, output_tokens=20, cost_usd=0.001, calls=1)

        if "json" in entry:
            return LLMResponse(
                text=json.dumps(entry["json"]), model=self.model, usage=usage
            )

        if "tool" in entry:
            return LLMResponse(
                text=entry.get("reasoning", f"Calling {entry['tool']}."),
                tool_calls=[
                    ToolCall(
                        id=f"call_{len(self.calls)}",
                        name=entry["tool"],
                        arguments=entry.get("args", {}),
                    )
                ],
                finish_reason="tool_use",
                model=self.model,
                usage=usage,
            )

        return LLMResponse(text=entry.get("text", ""), model=self.model, usage=usage)


# ----------------------------------------------------------------- fixtures


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Fully specified test settings, isolated from the developer's `.env`.

    `_env_file=None` is load-bearing. Without it `Settings()` reads the local
    `.env`, so unrelated local choices - a browser profile path, a lower
    session cap, headed mode - silently change unit-test behaviour and make
    failures depend on whose machine is running them.
    """
    return Settings(
        _env_file=None,
        environment="test",
        debug=True,
        browser_headless=True,
        browser_user_data_dir=None,
        browser_max_sessions=4,
        database_url="postgresql+asyncpg://unused/unused",
        llm_provider="anthropic",
        llm_model="scripted-1",
        embedding_provider="hash",
        embedding_dim=256,
        workspace_root=tmp_path / "workspaces",
        upload_root=tmp_path / "uploads",
        agent_max_steps=12,
        agent_max_replans=2,
        agent_max_consecutive_failures=2,
        email_dry_run=True,
        python_timeout_s=20.0,
        web_search_provider="duckduckgo",
    )


@pytest.fixture
def task_id() -> uuid.UUID:
    return uuid.uuid4()


@pytest.fixture
def workspace(settings: Settings, task_id: uuid.UUID) -> Workspace:
    return Workspace(settings.workspace_root, task_id)


@pytest.fixture
def trace(task_id: uuid.UUID) -> NullTraceRecorder:
    return NullTraceRecorder(task_id)


@pytest.fixture
def tool_context(
    settings: Settings,
    workspace: Workspace,
    trace: NullTraceRecorder,
    task_id: uuid.UUID,
) -> ToolContext:
    """A context with no database - side-effect idempotency is skipped."""
    return ToolContext(
        task_id=task_id,
        settings=settings,
        workspace=workspace,
        trace=trace,
        session_factory=None,
    )


@pytest.fixture
def registry():
    from app.tools.registry import build_default_registry

    return build_default_registry()


@pytest.fixture
def policy(settings: Settings, registry):
    from app.agent.policies import PolicyEngine

    return PolicyEngine(settings, registry)


# -------------------------------------------------------------- script kit


def understanding(objective: str, **overrides: Any) -> dict[str, Any]:
    payload = {
        "objective": objective,
        "deliverables": ["a file"],
        "success_criteria": ["the file exists"],
        "required_information": [],
        "constraints": [],
        "likely_tools": [],
        "needs_clarification": False,
        "clarifying_question": None,
    }
    payload.update(overrides)
    return {"json": payload}


def plan(*steps: str, rationale: str = "Straightforward.") -> dict[str, Any]:
    return {"json": {"rationale": rationale, "steps": list(steps), "tool_hints": []}}


def call(tool: str, reasoning: str = "", **args: Any) -> dict[str, Any]:
    return {"tool": tool, "args": args, "reasoning": reasoning or f"I need {tool}."}


def done(text: str = "All deliverables are produced.") -> dict[str, Any]:
    return {"text": text}


def validation(achieved: bool, **overrides: Any) -> dict[str, Any]:
    payload = {
        "goal_achieved": achieved,
        "reasoning": "checked",
        "unmet_criteria": [],
        "missing_work": [],
    }
    payload.update(overrides)
    return {"json": payload}


def final(summary: str = "Done.", **overrides: Any) -> dict[str, Any]:
    payload = {
        "success": True,
        "summary": summary,
        "deliverables": [],
        "actions_taken": [],
        "sources": [],
        "limitations": [],
        "unmet_criteria": [],
    }
    payload.update(overrides)
    return {"json": payload}


def llm_error(kind: LLMErrorKind = LLMErrorKind.SERVER) -> dict[str, Any]:
    return {"error": LLMError("scripted failure", kind=kind, provider="scripted")}


def iter_events(recorder: NullTraceRecorder, event_type: Any) -> Iterator[Any]:
    return (event for event in recorder.events if event.type is event_type)
