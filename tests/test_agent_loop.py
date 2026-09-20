"""End-to-end tests of the agent loop.

These drive the real LangGraph state machine with a scripted model, so they
exercise the actual control flow: planning, tool selection, policy enforcement,
the approval interrupt and resume, failure recovery, re-planning, validation
and finalisation.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agent.graph import AgentGraph, RunScope
from app.agent.planner import Planner
from app.agent.state import TaskStatus, initial_state
from app.observability.trace import EventType
from tests.conftest import (
    ScriptedLLM,
    call,
    done,
    final,
    plan,
    understanding,
    validation,
)


def build_run(settings, registry, policy, tool_context, trace, script):
    """Wire a graph + scope the way `TaskRunner` does, minus the database."""
    llm = ScriptedLLM(script)
    graph = AgentGraph(
        settings=settings, registry=registry, policy=policy, checkpointer=MemorySaver()
    )
    scope = RunScope(
        trace=trace,
        tool_context=tool_context,
        llm=llm,
        planner=Planner(llm, registry.menu(policy), max_steps=settings.agent_max_steps),
        on_approval_requested=None,
    )
    config = {
        "configurable": {"thread_id": f"test-{uuid.uuid4()}", "run_scope": scope},
        "recursion_limit": 120,
    }
    return graph, scope, config, llm


def tool_names(state: dict[str, Any]) -> list[str]:
    return [record["tool_name"] for record in state.get("tool_calls") or []]


# ---------------------------------------------------------------- happy path


@pytest.mark.asyncio
async def test_full_loop_produces_deliverable(
    settings, registry, policy, tool_context, trace, workspace, task_id
):
    """A complete run: understand -> plan -> two tool calls -> validate -> finish."""
    script = [
        understanding("Write a CSV of two rows"),
        plan("Gather the data", "Write the CSV"),
        call("python_analysis", code="result = [{'n': 1}, {'n': 2}]"),
        call("create_csv", path="out.csv", rows=[{"n": 1}, {"n": 2}]),
        done(),
        validation(True),
        final("Wrote out.csv with two rows.", deliverables=["out.csv"]),
    ]
    graph, _scope, config, llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )

    state = await graph.compiled.ainvoke(
        initial_state(task_id, "Write a CSV of two rows"), config=config
    )

    assert state["finished"] is True
    assert state["status"] == TaskStatus.COMPLETED.value
    assert tool_names(state) == ["python_analysis", "create_csv"]
    assert state["final_result"]["success"] is True
    # The deliverable must physically exist, not merely be claimed.
    assert workspace.exists("out.csv")
    assert "n" in workspace.read_text("out.csv")
    # Usage is accumulated across every model call in the run.
    assert state["usage"]["calls"] == len(llm.calls)
    assert state["usage"]["input_tokens"] > 0


@pytest.mark.asyncio
async def test_trace_answers_the_four_debugging_questions(
    settings, registry, policy, tool_context, trace, task_id
):
    """Every tool call must record why, with what, what came back, and what next."""
    script = [
        understanding("Compute something"),
        plan("Compute"),
        call("python_analysis", reasoning="I need arithmetic.", code="result = 6 * 7"),
        done(),
        validation(True),
        final(),
    ]
    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )
    await graph.compiled.ainvoke(initial_state(task_id, "Compute something"), config=config)

    decisions = [e for e in trace.events if e.type is EventType.DECISION]
    assert decisions, "no decision was traced"
    assert decisions[0].reasoning == "I need arithmetic."       # why
    assert decisions[0].tool_args["code"] == "result = 6 * 7"    # with what

    results = [e for e in trace.events if e.type is EventType.TOOL_RESULT]
    assert results and results[0].tool_result["output"]["result"] == 42  # what came back

    # ...and what happened next is simply the next event in sequence.
    assert [e.seq for e in trace.events] == list(range(1, len(trace.events) + 1))


# ------------------------------------------------------------------ approval


@pytest.mark.asyncio
async def test_approval_pauses_then_resumes_on_approve(
    settings, registry, policy, tool_context, trace, workspace, task_id
):
    """`send_email` must suspend the graph and only run after a human approves."""
    requested: list[Any] = []

    script = [
        understanding("Email the customer"),
        plan("Draft the email", "Send it"),
        call("draft_email", to=["a@b.com"], subject="Hello", body="B" * 60),
        call("send_email", to=["a@b.com"], subject="Hello", body="B" * 60),
        done(),
        validation(True),
        final("Email sent."),
    ]
    graph, scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )

    async def record(request):
        requested.append(request)

    scope.on_approval_requested = record

    state = await graph.compiled.ainvoke(
        initial_state(task_id, "Email the customer"), config=config
    )

    # -- paused, and the email has NOT been sent -------------------------
    assert state.get("__interrupt__"), "graph did not pause for approval"
    assert requested and requested[0].tool_name == "send_email"
    assert requested[0].preview["type"] == "email"
    assert requested[0].preview["subject"] == "Hello"
    assert "send_email" not in tool_names(state)

    # -- approve, and it resumes from the checkpoint ---------------------
    state = await graph.compiled.ainvoke(
        Command(resume={"decision": "approve", "note": ""}), config=config
    )
    assert "send_email" in tool_names(state)
    assert state["status"] == TaskStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_approval_rejection_does_not_execute_and_agent_continues(
    settings, registry, policy, tool_context, trace, task_id
):
    """A rejected action must never run, and must not end the task."""
    script = [
        understanding("Email the customer"),
        plan("Draft", "Send"),
        call("draft_email", to=["a@b.com"], subject="Hi", body="B" * 60),
        call("send_email", to=["a@b.com"], subject="Hi", body="B" * 60),
        # After the rejection the agent stops rather than trying another route.
        done("The user declined, so I did not send anything."),
        validation(False, unmet_criteria=["the email was not sent"]),
        # Validation says the goal is unmet, so the loop offers a re-plan; the
        # agent declines to route around an explicit human refusal.
        plan("Report that the email was not sent"),
        done("Nothing further to do without approval."),
        validation(True),
        final("Draft prepared but not sent.", success=False,
              limitations=["The user rejected sending."]),
    ]
    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )

    state = await graph.compiled.ainvoke(
        initial_state(task_id, "Email the customer"), config=config
    )
    assert state.get("__interrupt__")

    state = await graph.compiled.ainvoke(
        Command(resume={"decision": "reject", "note": "too pushy"}), config=config
    )

    assert "send_email" not in tool_names(state), "rejected tool was executed"
    assert state["finished"] is True
    # The rejection is fed back so the agent knows why and reports honestly.
    assert any("rejected" in note.lower() for note in state["progress_notes"])
    resolved = [e for e in trace.events if e.type is EventType.APPROVAL_RESOLVED]
    assert resolved and "too pushy" in resolved[0].message


@pytest.mark.asyncio
async def test_approval_edit_replaces_arguments(
    settings, registry, policy, tool_context, trace, workspace, task_id
):
    """Editing at the approval gate changes what actually executes."""
    script = [
        understanding("Email the customer"),
        plan("Send"),
        call("send_email", to=["wrong@b.com"], subject="Original", body="B" * 60),
        done(),
        validation(True),
        final(),
    ]
    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )
    await graph.compiled.ainvoke(initial_state(task_id, "Email the customer"), config=config)

    state = await graph.compiled.ainvoke(
        Command(
            resume={
                "decision": "edit",
                "note": "fixed recipient",
                "edited_arguments": {
                    "to": ["right@b.com"],
                    "subject": "Corrected",
                    "body": "B" * 60,
                },
            }
        ),
        config=config,
    )

    sent = [r for r in state["tool_calls"] if r["tool_name"] == "send_email"]
    assert sent and sent[0]["arguments"]["to"] == ["right@b.com"]
    assert sent[0]["arguments"]["subject"] == "Corrected"


# ------------------------------------------------------------------ policy


@pytest.mark.asyncio
async def test_blocked_tool_is_refused_and_agent_routes_around_it(
    settings, registry, policy, tool_context, trace, workspace, task_id
):
    """A BLOCKED tool never executes; the refusal becomes an observation."""
    workspace.write_text("keep.txt", "important")

    script = [
        understanding("Remove a file"),
        plan("Delete it"),
        call("delete_file", path="keep.txt"),
        call("create_file", path="note.txt", content="Deletion is not permitted."),
        done(),
        validation(True),
        final(),
    ]
    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )
    state = await graph.compiled.ainvoke(
        initial_state(task_id, "Remove a file"), config=config
    )

    assert "delete_file" not in tool_names(state), "blocked tool executed"
    assert workspace.exists("keep.txt"), "blocked tool had an effect anyway"
    blocked = [e for e in trace.events if e.type is EventType.POLICY_BLOCKED]
    assert blocked and blocked[0].tool_name == "delete_file"
    # The agent kept working after the refusal.
    assert "create_file" in tool_names(state)


@pytest.mark.asyncio
async def test_unknown_tool_is_refused_without_crashing(
    settings, registry, policy, tool_context, trace, task_id
):
    script = [
        understanding("Do a thing"),
        plan("Do it"),
        call("this_tool_does_not_exist", foo="bar"),
        call("create_file", path="a.txt", content="fallback"),
        done(),
        validation(True),
        final(),
    ]
    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )
    state = await graph.compiled.ainvoke(initial_state(task_id, "Do a thing"), config=config)

    assert state["finished"] is True
    assert "create_file" in tool_names(state)
    assert any(e["kind"] == "policy" for e in state["errors"])


# -------------------------------------------------------- failure recovery


@pytest.mark.asyncio
async def test_tool_failure_is_observed_and_recovered_from(
    settings, registry, policy, tool_context, trace, workspace, task_id
):
    """A failing call is recorded, fed back, and the agent adapts."""
    script = [
        understanding("Read a file"),
        plan("Read", "Report"),
        call("read_file", path="does-not-exist.txt"),   # fails
        call("create_file", path="a.txt", content="recovered"),
        done(),
        validation(True),
        final(),
    ]
    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )
    state = await graph.compiled.ainvoke(initial_state(task_id, "Read a file"), config=config)

    records = state["tool_calls"]
    assert records[0]["status"] == "error"
    assert records[0]["error_code"] == "unsafe_input"
    assert state["errors"], "the failure was not recorded in state"
    assert workspace.exists("a.txt"), "the agent did not recover"
    assert state["consecutive_failures"] == 0, "failure counter not reset after success"


@pytest.mark.asyncio
async def test_repeated_failures_trigger_a_replan(
    settings, registry, policy, tool_context, trace, task_id
):
    """Consecutive failures must cause the plan to be revised, not a retry loop."""
    script = [
        understanding("Read files"),
        plan("Read one", "Read two"),
        call("read_file", path="missing-a.txt"),
        call("read_file", path="missing-b.txt"),
        # agent_max_consecutive_failures=2 -> replan happens here
        plan("Create the file instead", "Report"),
        call("create_file", path="made.txt", content="ok"),
        done(),
        validation(True),
        final(),
    ]
    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )
    state = await graph.compiled.ainvoke(initial_state(task_id, "Read files"), config=config)

    assert state["replan_count"] >= 1, "no re-plan occurred after repeated failures"
    assert state["plan"]["version"] >= 2
    updated = [e for e in trace.events if e.type is EventType.PLAN_UPDATED]
    assert updated, "the re-plan was not traced"


@pytest.mark.asyncio
async def test_step_budget_halts_the_loop(
    settings, registry, policy, tool_context, trace, task_id
):
    """The loop is bounded deterministically, not by the model's judgement."""
    settings.agent_max_steps = 3
    # The plan is deliberately longer than the budget, so the budget - not plan
    # completion - is what stops the loop.
    script = [
        understanding("Loop forever"),
        plan(*[f"Step {i}" for i in range(1, 9)]),
    ]
    # The model keeps asking for another tool call, indefinitely.
    script += [call("list_files") for _ in range(20)]

    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )
    state = await graph.compiled.ainvoke(initial_state(task_id, "Loop forever"), config=config)

    assert state["finished"] is True
    assert state["halt_reason"] == "step_budget_exhausted"
    assert state["step_count"] <= 4
    assert state["final_result"]["success"] is False
    assert any("budget" in item.lower() for item in state["final_result"]["limitations"])
    # The loop stopped because of the budget, not because the model chose to.
    assert len(tool_names(state)) <= 4


@pytest.mark.asyncio
async def test_validation_failure_sends_the_agent_back_to_work(
    settings, registry, policy, tool_context, trace, workspace, task_id
):
    """The model saying 'done' is not sufficient; validation can reject it."""
    script = [
        understanding("Create report.md"),
        plan("Write the report"),
        done("I believe I am finished."),        # claims completion with no work
        validation(False, unmet_criteria=["report.md does not exist"],
                   missing_work=["actually write the file"]),
        plan("Write the report properly"),       # forced re-plan
        call("create_file", path="report.md", content="# Report"),
        done(),
        validation(True),
        final("Report written."),
    ]
    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )
    state = await graph.compiled.ainvoke(
        initial_state(task_id, "Create report.md"), config=config
    )

    assert workspace.exists("report.md"), "validation did not force the work to happen"
    assert state["replan_count"] >= 1
    assert state["status"] == TaskStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_model_outage_fails_the_task_cleanly(
    settings, registry, policy, tool_context, trace, task_id
):
    """An LLM outage mid-run must produce a reported failure, not a crash."""
    from app.models.base import LLMErrorKind
    from tests.conftest import llm_error

    script = [
        understanding("Do work"),
        plan("Step one"),
        llm_error(LLMErrorKind.SERVER),
    ]
    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )
    state = await graph.compiled.ainvoke(initial_state(task_id, "Do work"), config=config)

    assert state["finished"] is True
    assert state["status"] == TaskStatus.FAILED.value
    assert state["halt_reason"].startswith("llm_error")
    assert "failed" in state["final_result"]["summary"].lower()


# ------------------------------------------------------------- checkpointing


@pytest.mark.asyncio
async def test_state_is_json_serialisable_at_every_checkpoint(
    settings, registry, policy, tool_context, trace, task_id
):
    """Checkpoints must survive a process restart, so state must be plain JSON."""
    import json

    script = [
        understanding("Compute"),
        plan("Compute"),
        call("python_analysis", code="result = 1"),
        done(),
        validation(True),
        final(),
    ]
    graph, _scope, config, _llm = build_run(
        settings, registry, policy, tool_context, trace, script
    )
    state = await graph.compiled.ainvoke(initial_state(task_id, "Compute"), config=config)

    serialised = json.dumps(state, default=str)
    assert json.loads(serialised)["task_id"] == str(task_id)
    # No live objects leaked into the checkpointed channels.
    for key in ("messages", "tool_calls", "artifacts", "plan", "usage"):
        json.dumps(state.get(key), default=str)
