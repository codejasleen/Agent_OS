"""The agent loop, as an explicit state machine.

    understand -> plan -> decide -> policy -> [approval] -> execute
                            ^                                  |
                            |                              observe
                            |                                  |
                          replan <---- evaluate ---------------+
                                          |
                                       validate -> finalize -> END

LangGraph supplies durable execution and checkpointing; it does not supply the
architecture. Every node below is a plain async function over `AgentState`, and
the routing is ordinary conditional edges - so the control flow is readable
without knowing the framework, and the framework could be swapped without
rewriting the agent.

Two properties are worth calling out:

* **The loop is real.** Nothing predetermines the tool sequence. `decide` picks
  one action from the current state, and the graph comes back to `decide` after
  every observation. The demo scenarios emerge from this, they are not encoded.
* **Approval is a checkpoint, not a callback.** The `approval` node calls
  LangGraph's `interrupt()`, which suspends the graph and persists its state.
  The process can exit entirely; approving later resumes from the saved state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agent.planner import Planner
from app.agent.policies import PolicyEngine
from app.agent.prompts import IDENTITY, decision_prompt
from app.agent.state import (
    ActionDecision,
    AgentState,
    ApprovalRequest,
    Plan,
    ResultValidation,
    StepStatus,
    TaskStatus,
    ToolCallRecord,
    add_usage,
    load_plan,
    load_understanding,
    store_plan,
)
from app.config.settings import Settings
from app.models.base import ImagePart, LLMClient, LLMError, Message, Role, TextPart
from app.observability.trace import EventType, TraceRecorder
from app.tools.base import ToolContext, ToolResult
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

try:  # LangGraph >= 0.2.24
    from langgraph.types import Command, interrupt
except ImportError:  # pragma: no cover - older LangGraph
    Command = None  # type: ignore[assignment]
    interrupt = None  # type: ignore[assignment]


#: How many recent conversation turns to keep verbatim before summarising.
CONVERSATION_WINDOW = 24


@dataclass
class RunScope:
    """Per-run dependencies. Lives in the LangGraph config, not in the state.

    Anything here is a live object (a trace recorder, a browser manager) and
    must never be checkpointed - which is exactly why it is kept out of
    `AgentState`.
    """

    trace: TraceRecorder
    tool_context: ToolContext
    llm: LLMClient
    planner: Planner
    on_approval_requested: Any = None
    on_state_snapshot: Any = None
    extra: dict[str, Any] = field(default_factory=dict)


class AgentGraph:
    """Builds and owns the compiled agent graph."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: ToolRegistry,
        policy: PolicyEngine,
        checkpointer: Any = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.policy = policy
        self.checkpointer = checkpointer
        self.tool_specs = registry.specs(policy)
        self.compiled = self._build()

    # ------------------------------------------------------------- build
    def _build(self) -> Any:
        graph: StateGraph = StateGraph(AgentState)

        graph.add_node("understand", self.node_understand)
        graph.add_node("plan", self.node_plan)
        graph.add_node("decide", self.node_decide)
        graph.add_node("policy", self.node_policy)
        graph.add_node("approval", self.node_approval)
        graph.add_node("execute", self.node_execute)
        graph.add_node("observe", self.node_observe)
        graph.add_node("evaluate", self.node_evaluate)
        graph.add_node("replan", self.node_replan)
        graph.add_node("validate", self.node_validate)
        graph.add_node("finalize", self.node_finalize)

        graph.add_edge(START, "understand")
        graph.add_conditional_edges(
            "understand",
            lambda s: "finalize" if s.get("finished") else "plan",
            {"plan": "plan", "finalize": "finalize"},
        )
        graph.add_edge("plan", "decide")

        graph.add_conditional_edges(
            "decide",
            self.route_after_decide,
            {"policy": "policy", "validate": "validate"},
        )
        graph.add_conditional_edges(
            "policy",
            self.route_after_policy,
            {"approval": "approval", "execute": "execute", "observe": "observe"},
        )
        graph.add_conditional_edges(
            "approval",
            self.route_after_approval,
            {"execute": "execute", "observe": "observe"},
        )
        graph.add_edge("execute", "observe")
        graph.add_edge("observe", "evaluate")

        graph.add_conditional_edges(
            "evaluate",
            self.route_after_evaluate,
            {"decide": "decide", "replan": "replan", "validate": "validate"},
        )
        graph.add_edge("replan", "decide")

        graph.add_conditional_edges(
            "validate",
            self.route_after_validate,
            {"replan": "replan", "finalize": "finalize"},
        )
        graph.add_edge("finalize", END)

        return graph.compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------- nodes
    async def node_understand(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        scope = _scope(config)
        await scope.trace.emit(
            EventType.NODE_ENTER, node="understand", message="Analysing the objective"
        )

        understanding, usage = await scope.planner.understand(
            state["goal"], state.get("task_context")
        )

        await scope.trace.emit(
            EventType.UNDERSTANDING,
            node="understand",
            message=understanding.objective,
            data=understanding.model_dump(mode="json"),
            usage=usage,
        )

        # Only stop for clarification when the task genuinely cannot start.
        if understanding.needs_clarification and understanding.clarifying_question:
            return {
                "understanding": understanding.model_dump(mode="json"),
                "usage": add_usage(state, usage),
                "finished": True,
                "status": TaskStatus.FAILED.value,
                "halt_reason": "needs_clarification",
                "final_result": {
                    "success": False,
                    "summary": (
                        "I need more information before I can start: "
                        f"{understanding.clarifying_question}"
                    ),
                    "limitations": ["The objective was ambiguous."],
                },
            }

        return {
            "understanding": understanding.model_dump(mode="json"),
            "usage": add_usage(state, usage),
            "status": TaskStatus.RUNNING.value,
        }

    async def node_plan(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        scope = _scope(config)
        await scope.trace.emit(EventType.NODE_ENTER, node="plan", message="Creating a plan")

        understanding = load_understanding(state)
        assert understanding is not None
        plan, usage = await scope.planner.create_plan(state["goal"], understanding)

        await scope.trace.emit(
            EventType.PLAN_CREATED,
            node="plan",
            message=f"Plan with {len(plan.steps)} steps",
            reasoning=plan.rationale,
            data=store_plan(plan),
            usage=usage,
        )

        messages = [
            Message.system(IDENTITY),
            Message.user(
                f"OBJECTIVE:\n{state['goal']}\n\n"
                + (
                    f"CONTEXT PROVIDED BY THE USER:\n{state.get('task_context')}\n\n"
                    if state.get("task_context")
                    else ""
                )
                + f"YOUR PLAN:\n{plan.render()}"
            ),
        ]

        return {
            "plan": store_plan(plan),
            "messages": _dump(messages),
            "usage": add_usage(state, usage),
        }

    async def node_decide(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Choose exactly one next action from the current state."""
        scope = _scope(config)
        plan = load_plan(state)
        step = plan.next_step() if plan else None

        last_error = None
        errors = state.get("errors") or []
        if errors and state.get("consecutive_failures", 0) > 0:
            last_error = errors[-1].get("message")

        instruction = decision_prompt(
            goal=state["goal"],
            plan_render=plan.render() if plan else "",
            current_step=step.description if step else None,
            step_count=state.get("step_count", 0),
            max_steps=self.settings.agent_max_steps,
            progress_notes=state.get("progress_notes", []),
            last_error=last_error,
        )

        messages = _load(state) + [Message.user(instruction)]
        messages = _trim(messages)

        try:
            response = await scope.llm.chat(
                messages, tools=self.tool_specs, tool_choice="auto"
            )
        except LLMError as exc:
            await scope.trace.emit(
                EventType.TOOL_ERROR,
                node="decide",
                level="error",
                message=f"the model could not produce a decision: {exc.message}",
                error={"code": exc.kind.value, "message": exc.message},
            )
            return {
                "finished": True,
                "status": TaskStatus.FAILED.value,
                "halt_reason": f"llm_error:{exc.kind.value}",
                "final_result": {
                    "success": False,
                    "summary": f"The task stopped because the model failed: {exc.message}",
                    "limitations": ["The language model became unavailable mid-task."],
                },
            }

        updates: dict[str, Any] = {
            "usage": add_usage(state, response.usage),
            "step_count": state.get("step_count", 0) + 1,
        }

        if not response.has_tool_calls:
            # No tool call means the model believes it is finished. That belief
            # is then checked by `validate`, not taken at face value.
            await scope.trace.emit(
                EventType.DECISION,
                node="decide",
                message="Model reports the objective is complete",
                reasoning=response.text,
                usage=response.usage,
            )
            updates["messages"] = _dump(_load(state) + [Message.assistant(response.text)])
            updates["pending_action"] = None
            return updates

        call = response.tool_calls[0]
        decision = ActionDecision(
            kind="tool",
            tool_name=call.name,
            arguments=call.arguments,
            reasoning=response.text or "",
            step_id=step.id if step else None,
        )

        await scope.trace.emit(
            EventType.DECISION,
            node="decide",
            message=f"Selected {call.name}",
            tool_name=call.name,
            tool_args=call.arguments,
            reasoning=response.text or "(no explicit reasoning given)",
            step_index=decision.step_id,
            usage=response.usage,
        )

        # Record the assistant turn including the tool call, so the provider
        # sees a well-formed call/result pair on the next round-trip.
        conversation = _load(state) + [
            Message.assistant(response.text, tool_calls=[call])
        ]
        updates["messages"] = _dump(conversation)
        updates["pending_action"] = decision.model_dump(mode="json") | {"call_id": call.id}
        return updates

    async def node_policy(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Enforce the permission model. This is the gate, not the prompt."""
        scope = _scope(config)
        action = state.get("pending_action") or {}
        tool_name = action.get("tool_name") or ""
        arguments = action.get("arguments") or {}

        tool = self.registry.get(tool_name)
        decision = self.policy.check(
            tool, tool_name, arguments, previous_calls=state.get("tool_calls", [])
        )

        await scope.trace.emit(
            EventType.POLICY_CHECK if decision.allowed else EventType.POLICY_BLOCKED,
            node="policy",
            level="info" if decision.allowed else "warning",
            message=(
                f"{tool_name}: {decision.permission.value}"
                + (" - approval required" if decision.requires_approval else "")
            ),
            tool_name=tool_name,
            data=decision.to_dict(),
        )

        if not decision.allowed:
            # Feed the refusal back as an observation so the agent re-plans
            # around it instead of retrying.
            conversation = _load(state)
            conversation.append(
                Message.tool_result(
                    action.get("call_id", ""),
                    f"REFUSED BY POLICY: {decision.reason}",
                    is_error=True,
                )
            )
            return {
                "messages": _dump(conversation),
                "pending_action": None,
                "policy_refusal": decision.reason,
                "errors": [
                    *(state.get("errors") or []),
                    {
                        "kind": "policy",
                        "tool": tool_name,
                        "message": decision.reason,
                    },
                ],
                "progress_notes": [
                    *(state.get("progress_notes") or []),
                    f"Policy refused {tool_name}: {decision.reason}",
                ],
                "consecutive_failures": state.get("consecutive_failures", 0) + 1,
            }

        return {
            "pending_action": {**action, "policy": decision.to_dict()},
        }

    async def node_approval(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Pause the task and wait for a human decision.

        `interrupt()` suspends the graph and persists the checkpoint. This
        function re-runs from the top when the task resumes, so the approval
        record is created with a deterministic id and upserted rather than
        duplicated.
        """
        scope = _scope(config)
        action = state.get("pending_action") or {}
        tool_name = action.get("tool_name") or ""
        arguments = action.get("arguments") or {}
        policy_info = action.get("policy") or {}

        request = ApprovalRequest(
            id=_approval_id(state, tool_name, arguments),
            tool_name=tool_name,
            arguments=arguments,
            reason=policy_info.get("reason", "This action requires approval."),
            risk=policy_info.get("risk", "medium"),
            preview=_approval_preview(tool_name, arguments),
            step_id=action.get("step_id"),
        )

        if scope.on_approval_requested is not None:
            await scope.on_approval_requested(request)

        await scope.trace.emit(
            EventType.APPROVAL_REQUESTED,
            node="approval",
            level="warning",
            message=f"Waiting for approval to run {tool_name}",
            tool_name=tool_name,
            tool_args=arguments,
            reasoning=action.get("reasoning"),
            data=request.model_dump(mode="json"),
        )

        if interrupt is None:  # pragma: no cover - very old LangGraph
            raise RuntimeError(
                "this LangGraph version does not support interrupt(); "
                "upgrade to >=0.2.24 for human-in-the-loop approval"
            )

        # Suspends here. Resuming supplies the human's decision.
        raw_decision: dict[str, Any] = interrupt(request.model_dump(mode="json"))

        verdict = str(raw_decision.get("decision", "reject")).lower()
        note = str(raw_decision.get("note", "") or "")
        edited = raw_decision.get("edited_arguments")

        await scope.trace.emit(
            EventType.APPROVAL_RESOLVED,
            node="approval",
            message=f"Human {verdict}ed {tool_name}" + (f": {note}" if note else ""),
            tool_name=tool_name,
            data={"decision": verdict, "note": note, "edited": bool(edited)},
        )

        if verdict in ("approve", "approved", "edit", "edited"):
            final_arguments = edited if edited else arguments
            return {
                "pending_action": {
                    **action,
                    "arguments": final_arguments,
                    "approved": True,
                    "approval_note": note,
                },
                "pending_approval": None,
                "status": TaskStatus.RUNNING.value,
            }

        conversation = _load(state)
        conversation.append(
            Message.tool_result(
                action.get("call_id", ""),
                f"REJECTED BY THE USER: {note or 'no reason given'}. "
                "Do not attempt this action again. Continue with the rest of the "
                "objective, or finish and report what was not done.",
                is_error=True,
            )
        )
        return {
            "messages": _dump(conversation),
            "pending_action": None,
            "pending_approval": None,
            "status": TaskStatus.RUNNING.value,
            "progress_notes": [
                *(state.get("progress_notes") or []),
                f"User rejected {tool_name}" + (f" ({note})" if note else ""),
            ],
        }

    async def node_execute(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        scope = _scope(config)
        action = state.get("pending_action") or {}
        tool_name = action.get("tool_name") or ""
        arguments = action.get("arguments") or {}

        tool = self.registry.require(tool_name)
        scope.tool_context.approved = bool(action.get("approved"))

        result = await tool.run(
            scope.tool_context,
            arguments,
            step_index=action.get("step_id"),
            reasoning=action.get("reasoning"),
        )

        record = ToolCallRecord(
            id=action.get("call_id", ""),
            step_id=action.get("step_id"),
            tool_name=tool_name,
            arguments=arguments,
            reasoning=action.get("reasoning", ""),
            status=result.status,
            summary=result.summary,
            error_code=result.error.code.value if result.error else None,
            error_message=result.error.message if result.error else None,
            duration_ms=result.duration_ms,
            attempts=result.attempts,
        )

        return {
            "pending_action": {**action, "result": result.to_trace()},
            "tool_calls": [*(state.get("tool_calls") or []), record.model_dump(mode="json")],
            "last_result": result.to_trace(),
            "result_images": [image.model_dump() for image in result.images],
            "artifacts": [
                *(state.get("artifacts") or []),
                *[a.model_dump(mode="json") for a in result.artifacts],
            ],
        }

    async def node_observe(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Fold the tool result back into the conversation and the plan."""
        scope = _scope(config)
        action = state.get("pending_action") or {}
        raw_result = state.get("last_result")

        if raw_result is None:
            # Reached when policy or approval refused the action; the refusal
            # has already been appended as an observation.
            return {"pending_action": None, "last_result": None}

        result = ToolResult.model_validate(raw_result)
        tool = self.registry.get(result.tool_name)
        limit = tool.observation_limit if tool else 6000

        conversation = _load(state)
        conversation.append(
            Message.tool_result(
                action.get("call_id", ""),
                result.observation_text(limit=limit),
                is_error=not result.ok,
            )
        )

        # Screenshots go in a following user turn: tool-result blocks accept
        # images on some providers and not others, and this shape works on all.
        images = state.get("result_images") or []
        if images:
            parts: list[Any] = [
                TextPart(text="Screenshot of the current page state:"),
                *[ImagePart(**image) for image in images],
            ]
            conversation.append(Message.user(parts))

        plan = load_plan(state)
        notes = list(state.get("progress_notes") or [])
        updates: dict[str, Any] = {}

        if result.ok:
            notes.append(f"{result.tool_name}: {result.summary}")
            if plan is not None:
                step = plan.get(action.get("step_id")) if action.get("step_id") else None
                if step is None:
                    step = plan.next_step()
                if step is not None:
                    step.attempts += 1
                    # A step is complete when the agent moves past it; the
                    # decide node re-reads the plan each turn, so an optimistic
                    # mark that turns out wrong is corrected by re-planning.
                    step.status = StepStatus.DONE
                    updates["plan"] = store_plan(plan)
            updates["consecutive_failures"] = 0
        else:
            message = result.error.message if result.error else "unknown error"
            notes.append(f"{result.tool_name} FAILED: {message}")
            if plan is not None:
                step = plan.next_step()
                if step is not None:
                    step.attempts += 1
                    if step.attempts >= 3:
                        step.status = StepStatus.FAILED
                        step.notes = message[:200]
                        updates["plan"] = store_plan(plan)
            updates["consecutive_failures"] = state.get("consecutive_failures", 0) + 1
            updates["errors"] = [
                *(state.get("errors") or []),
                {
                    "kind": "tool",
                    "tool": result.tool_name,
                    "code": result.error.code.value if result.error else "unknown",
                    "message": message,
                },
            ]

        await scope.trace.emit(
            EventType.OBSERVATION,
            node="observe",
            level="info" if result.ok else "warning",
            message=notes[-1],
            tool_name=result.tool_name,
            step_index=action.get("step_id"),
        )

        updates["messages"] = _dump(conversation)
        updates["progress_notes"] = notes
        updates["pending_action"] = None
        updates["last_result"] = None
        updates["result_images"] = []
        return updates

    async def node_evaluate(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Decide whether to continue, re-plan, or stop. No LLM call here.

        Loop control is deterministic on purpose: budgets and failure counters
        are the safety net for a model that would otherwise happily iterate
        forever, so they must not themselves depend on the model.
        """
        scope = _scope(config)
        failures = state.get("consecutive_failures", 0)
        steps = state.get("step_count", 0)
        replans = state.get("replan_count", 0)

        if steps >= self.settings.agent_max_steps:
            await scope.trace.emit(
                EventType.VALIDATION,
                node="evaluate",
                level="warning",
                message=f"Step budget exhausted after {steps} actions",
            )
            return {"halt_reason": "step_budget_exhausted", "needs_replan": False}

        if failures >= self.settings.agent_max_consecutive_failures:
            if replans >= self.settings.agent_max_replans:
                await scope.trace.emit(
                    EventType.VALIDATION,
                    node="evaluate",
                    level="error",
                    message="Repeated failures and no re-plan budget left",
                )
                return {"halt_reason": "repeated_failures", "needs_replan": False}
            await scope.trace.emit(
                EventType.VALIDATION,
                node="evaluate",
                level="warning",
                message=f"{failures} consecutive failures - re-planning",
            )
            return {"needs_replan": True}

        plan = load_plan(state)
        if plan is not None and plan.is_complete:
            return {"needs_replan": False, "halt_reason": "plan_complete"}

        return {"needs_replan": False}

    async def node_replan(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        scope = _scope(config)
        plan = load_plan(state) or Plan()
        errors = state.get("errors") or []

        await scope.trace.emit(
            EventType.NODE_ENTER, node="replan", message="Revising the plan after failures"
        )

        revised, usage = await scope.planner.replan(
            state["goal"],
            load_understanding(state),
            plan,
            recent_failures=[str(e.get("message", "")) for e in errors[-5:]],
            progress_notes=state.get("progress_notes", []),
        )

        await scope.trace.emit(
            EventType.PLAN_UPDATED,
            node="replan",
            message=f"Revised plan v{revised.version} with {len(revised.steps)} steps",
            reasoning=revised.rationale,
            data=store_plan(revised),
            usage=usage,
        )

        conversation = _load(state)
        conversation.append(
            Message.user(
                "You have revised your plan after the recent failures. "
                f"The updated plan is:\n{revised.render()}\n\n"
                "Continue from here. Do not repeat completed steps, and do not "
                "retry the failed approach unchanged."
            )
        )

        return {
            "plan": store_plan(revised),
            "messages": _dump(conversation),
            "replan_count": state.get("replan_count", 0) + 1,
            "consecutive_failures": 0,
            "needs_replan": False,
            "usage": add_usage(state, usage),
        }

    async def node_validate(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Check the objective against the evidence before declaring success."""
        scope = _scope(config)
        await scope.trace.emit(
            EventType.NODE_ENTER, node="validate", message="Checking the objective was met"
        )

        validation, usage = await scope.planner.validate(
            state["goal"],
            load_understanding(state),
            load_plan(state),
            progress_notes=state.get("progress_notes", []),
            artifacts=state.get("artifacts", []),
        )

        await scope.trace.emit(
            EventType.VALIDATION,
            node="validate",
            level="info" if validation.goal_achieved else "warning",
            message=(
                "Objective met" if validation.goal_achieved else "Objective NOT yet met"
            ),
            reasoning=validation.reasoning,
            data=validation.model_dump(mode="json"),
            usage=usage,
        )

        return {
            "validation": validation.model_dump(mode="json"),
            "usage": add_usage(state, usage),
        }

    async def node_finalize(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        scope = _scope(config)

        if state.get("final_result"):
            # Set by an early halt (clarification needed, model failure).
            return {"finished": True}

        validation_raw = state.get("validation")
        validation = ResultValidation.model_validate(validation_raw) if validation_raw else None

        result, usage = await scope.planner.summarise(
            state["goal"],
            load_understanding(state),
            progress_notes=state.get("progress_notes", []),
            artifacts=state.get("artifacts", []),
            validation=validation,
            sources=_collect_sources(state),
        )

        halt = state.get("halt_reason")
        if halt in ("step_budget_exhausted", "repeated_failures"):
            result.success = False
            result.limitations.append(_halt_explanation(halt, self.settings))

        status = TaskStatus.COMPLETED if result.success else TaskStatus.FAILED

        await scope.trace.emit(
            EventType.TASK_COMPLETED if result.success else EventType.TASK_FAILED,
            node="finalize",
            level="info" if result.success else "warning",
            message=result.summary[:500],
            data=result.model_dump(mode="json"),
            usage=usage,
        )

        return {
            "final_result": result.model_dump(mode="json"),
            "status": status.value,
            "finished": True,
            "usage": add_usage(state, usage),
        }

    # ------------------------------------------------------------ routing
    @staticmethod
    def route_after_decide(state: AgentState) -> str:
        if state.get("finished"):
            return "validate"
        return "policy" if state.get("pending_action") else "validate"

    @staticmethod
    def route_after_policy(state: AgentState) -> str:
        action = state.get("pending_action")
        if not action:
            return "observe"  # refused; the refusal is already an observation
        policy_info = action.get("policy") or {}
        if policy_info.get("requires_approval"):
            return "approval"
        return "execute"

    @staticmethod
    def route_after_approval(state: AgentState) -> str:
        return "execute" if state.get("pending_action") else "observe"

    def route_after_evaluate(self, state: AgentState) -> str:
        if state.get("needs_replan"):
            return "replan"
        if state.get("halt_reason"):
            return "validate"
        return "decide"

    def route_after_validate(self, state: AgentState) -> str:
        validation = state.get("validation") or {}
        achieved = bool(validation.get("goal_achieved"))
        halted = state.get("halt_reason") in (
            "step_budget_exhausted",
            "repeated_failures",
            "needs_clarification",
        )

        if achieved or halted or state.get("finished"):
            return "finalize"

        # Not achieved and budget remains: go back around rather than
        # declaring success on the model's say-so.
        if (
            state.get("replan_count", 0) < self.settings.agent_max_replans
            and state.get("step_count", 0) < self.settings.agent_max_steps
        ):
            return "replan"
        return "finalize"


# ---------------------------------------------------------------- helpers


def _scope(config: RunnableConfig) -> RunScope:
    scope = (config or {}).get("configurable", {}).get("run_scope")
    if scope is None:
        raise RuntimeError("run_scope is missing from the graph config")
    return scope


def _dump(messages: list[Message]) -> list[dict[str, Any]]:
    return [message.model_dump(mode="json") for message in messages]


def _load(state: AgentState) -> list[Message]:
    return [Message.model_validate(raw) for raw in state.get("messages") or []]


def _prune_screenshots(messages: list[Message]) -> list[Message]:
    """Keep only the most recent screenshot; older ones become a text note.

    Screenshots are resent on every turn, so the Nth one is paid for N times.
    On a measured five-step browser task that re-reading was the single largest
    component of the token bill.

    Only the *image* is dropped. The accompanying text and the tool result that
    produced it - including the element list the agent acts on - are untouched,
    so nothing the agent needs to choose its next action is lost. The newest
    screenshot always survives, so current visual state is still perceivable.
    """
    last_image_index: int | None = None
    for index, message in enumerate(messages):
        if any(isinstance(part, ImagePart) for part in message.parts()):
            last_image_index = index

    if last_image_index is None:
        return messages

    pruned: list[Message] = []
    for index, message in enumerate(messages):
        parts = message.parts()
        images = [part for part in parts if isinstance(part, ImagePart)]

        if index == last_image_index or not images:
            pruned.append(message)
            continue

        kept: list[Any] = [part for part in parts if isinstance(part, TextPart)]
        kept.append(
            TextPart(
                text=(
                    f"[{len(images)} earlier screenshot(s) omitted to save context. "
                    "Only the current page view is kept; the element list from that "
                    "step remains in the tool result above. Call browser_observe if "
                    "you need to see the page again.]"
                )
            )
        )
        pruned.append(
            Message(
                role=message.role,
                content=kept,
                tool_calls=message.tool_calls,
                tool_call_id=message.tool_call_id,
                is_error=message.is_error,
            )
        )

    return pruned


def _trim(messages: list[Message], window: int = CONVERSATION_WINDOW) -> list[Message]:
    """Keep the conversation bounded without breaking tool call/result pairing.

    Two independent reductions:

    * stale screenshots are pruned on every turn, regardless of length;
    * once the conversation exceeds `window`, older turns are dropped rather
      than summarised, because `progress_notes` already carries a running
      summary into every decision prompt.
    """
    messages = _prune_screenshots(messages)

    if len(messages) <= window + 2:
        return messages

    head = [m for m in messages[:2] if m.role in (Role.SYSTEM, Role.USER)]
    tail = messages[-window:]

    # Never start the tail with an orphaned tool result.
    while tail and tail[0].role is Role.TOOL:
        tail = tail[1:]

    notice = Message.user(
        f"[{len(messages) - len(head) - len(tail)} earlier turns omitted. "
        "Your progress notes above summarise them.]"
    )
    return [*head, notice, *tail]


def _approval_id(state: AgentState, tool_name: str, arguments: dict[str, Any]) -> str:
    """Deterministic id so a resumed node reuses the same approval record."""
    import hashlib
    import uuid as _uuid

    digest = hashlib.sha256(
        f"{state['task_id']}|{state.get('step_count', 0)}|{tool_name}|"
        f"{sorted(arguments.items(), key=lambda kv: kv[0])}".encode()
    ).hexdigest()
    return str(_uuid.UUID(digest[:32]))


def _approval_preview(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The fields the approval UI should show prominently."""
    if tool_name == "send_email":
        return {
            "type": "email",
            "to": arguments.get("to", []),
            "cc": arguments.get("cc", []),
            "subject": arguments.get("subject", ""),
            "body": arguments.get("body", ""),
        }
    if tool_name == "submit_form":
        return {
            "type": "form",
            "confirmation": arguments.get("confirmation", ""),
            "submit_element_index": arguments.get("submit_element_index"),
        }
    return {"type": "generic", "arguments": arguments}


def _collect_sources(state: AgentState) -> list[str]:
    """URLs and document citations seen during the run, for the final report."""
    sources: list[str] = []
    for record in state.get("tool_calls") or []:
        arguments = record.get("arguments") or {}
        for key in ("url", "document_id"):
            value = arguments.get(key)
            if isinstance(value, str) and value and value not in sources:
                sources.append(value)
    for note in state.get("progress_notes") or []:
        if "http://" in note or "https://" in note:
            for token in note.split():
                if token.startswith(("http://", "https://")) and token not in sources:
                    sources.append(token.rstrip(".,);"))
    return sources[:60]


def _halt_explanation(halt: str, settings: Settings) -> str:
    if halt == "step_budget_exhausted":
        return (
            f"Stopped after the {settings.agent_max_steps}-action budget was reached; "
            "the results above are what had been gathered by then."
        )
    return (
        "Stopped after repeated tool failures that re-planning did not resolve. "
        "See the trace for the specific errors."
    )
