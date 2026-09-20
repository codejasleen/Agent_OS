"""Planning, re-planning, validation and final answer synthesis.

Separated from the graph so each reasoning step is independently testable: you
can hand `Planner` a fake LLM and assert on the plan it produces without
constructing a graph, a database or a checkpointer.
"""

from __future__ import annotations

from typing import Any

from app.agent import prompts
from app.agent.state import (
    FinalResult,
    Plan,
    PlanDraft,
    PlanStep,
    ResultValidation,
    StepStatus,
    TaskUnderstanding,
)
from app.models.base import LLMClient, LLMError, Message, Usage


class Planner:
    def __init__(self, llm: LLMClient, tool_menu: str, *, max_steps: int = 12) -> None:
        self.llm = llm
        self.tool_menu = tool_menu
        self.max_steps = max_steps

    # ------------------------------------------------------------ understand
    async def understand(
        self, goal: str, task_context: dict[str, Any] | None = None
    ) -> tuple[TaskUnderstanding, Usage]:
        context_block = ""
        if task_context:
            context_block = f"\n\nADDITIONAL CONTEXT SUPPLIED BY THE USER:\n{task_context}"

        messages = [
            Message.system(prompts.IDENTITY),
            Message.user(
                f"AVAILABLE TOOLS:\n{self.tool_menu}\n\n"
                f"USER OBJECTIVE:\n{goal}{context_block}\n\n"
                f"{prompts.UNDERSTANDING_PROMPT}"
            ),
        ]
        try:
            return await self.llm.structured(messages, TaskUnderstanding)
        except LLMError:
            # A failure to produce structured understanding should not end the
            # task - fall back to treating the goal as its own objective.
            return (
                TaskUnderstanding(
                    objective=goal,
                    deliverables=[],
                    success_criteria=[f"The user's objective is satisfied: {goal}"],
                ),
                Usage(),
            )

    # ---------------------------------------------------------------- plan
    async def create_plan(
        self, goal: str, understanding: TaskUnderstanding
    ) -> tuple[Plan, Usage]:
        messages = [
            Message.system(prompts.IDENTITY),
            Message.user(
                f"AVAILABLE TOOLS:\n{self.tool_menu}\n\n"
                f"OBJECTIVE: {understanding.objective}\n"
                f"DELIVERABLES: {_bullets(understanding.deliverables)}\n"
                f"SUCCESS CRITERIA: {_bullets(understanding.success_criteria)}\n"
                f"INFORMATION NEEDED: {_bullets(understanding.required_information)}\n"
                f"CONSTRAINTS: {_bullets(understanding.constraints)}\n\n"
                f"{prompts.PLANNING_PROMPT}"
            ),
        ]
        try:
            draft, usage = await self.llm.structured(messages, PlanDraft)
        except LLMError:
            # A planner that cannot produce a plan must not end the task. The
            # generic plan still gives the loop a frame, and the decide node
            # re-reads the state every turn regardless.
            return _fallback_plan(goal), Usage()

        plan = draft.to_plan(version=1)
        if not plan.steps:
            plan = _fallback_plan(goal)
        return plan, usage

    # -------------------------------------------------------------- replan
    async def replan(
        self,
        goal: str,
        understanding: TaskUnderstanding | None,
        plan: Plan,
        *,
        recent_failures: list[str],
        progress_notes: list[str],
    ) -> tuple[Plan, Usage]:
        completed = [step.description for step in plan.completed]

        messages = [
            Message.system(prompts.IDENTITY),
            Message.user(
                f"AVAILABLE TOOLS:\n{self.tool_menu}\n\n"
                f"OBJECTIVE: {understanding.objective if understanding else goal}\n\n"
                f"CURRENT PLAN:\n{plan.render()}\n\n"
                f"ALREADY COMPLETED:\n{_bullets(completed)}\n\n"
                f"WHAT HAS HAPPENED:\n{_bullets(progress_notes[-15:])}\n\n"
                f"RECENT FAILURES:\n{_bullets(recent_failures)}\n\n"
                f"{prompts.REPLAN_PROMPT}"
            ),
        ]
        try:
            draft, usage = await self.llm.structured(messages, PlanDraft)
        except LLMError:
            # Re-planning is itself a recovery path, so it must not be the
            # thing that kills the run. Keep the current plan and let the
            # deterministic budgets in `evaluate` bound the loop.
            return plan, Usage()

        revised = draft.to_plan(version=plan.version + 1)
        if not revised.steps:
            return plan, usage

        _carry_over_completion(plan, revised)
        return revised, usage

    # ------------------------------------------------------------ validate
    async def validate(
        self,
        goal: str,
        understanding: TaskUnderstanding | None,
        plan: Plan | None,
        *,
        progress_notes: list[str],
        artifacts: list[dict[str, Any]],
    ) -> tuple[ResultValidation, Usage]:
        criteria = understanding.success_criteria if understanding else []
        artifact_names = [
            str(a.get("relative_path") or a.get("name", "")) for a in artifacts
        ]

        messages = [
            Message.system(prompts.IDENTITY),
            Message.user(
                f"OBJECTIVE: {understanding.objective if understanding else goal}\n\n"
                f"SUCCESS CRITERIA:\n{_bullets(criteria)}\n\n"
                f"PLAN STATUS:\n{plan.render() if plan else '(no plan)'}\n\n"
                f"WHAT THE AGENT DID:\n{_bullets(progress_notes[-25:])}\n\n"
                f"ARTIFACTS PRODUCED:\n{_bullets(artifact_names)}\n\n"
                f"{prompts.VALIDATION_PROMPT}"
            ),
        ]
        try:
            return await self.llm.structured(messages, ResultValidation)
        except LLMError:
            # If the judge itself fails, do not silently pass the task.
            return (
                ResultValidation(
                    goal_achieved=False,
                    reasoning="Validation could not be completed (model error).",
                ),
                Usage(),
            )

    # -------------------------------------------------------------- finish
    async def summarise(
        self,
        goal: str,
        understanding: TaskUnderstanding | None,
        *,
        progress_notes: list[str],
        artifacts: list[dict[str, Any]],
        validation: ResultValidation | None,
        sources: list[str],
    ) -> tuple[FinalResult, Usage]:
        artifact_lines = [
            f"{a.get('relative_path') or a.get('name')} - {a.get('description', '')}"
            for a in artifacts
        ]
        validation_block = ""
        if validation is not None:
            validation_block = (
                f"\n\nSELF-ASSESSMENT: goal_achieved={validation.goal_achieved}. "
                f"{validation.reasoning}\n"
                f"Unmet criteria: {_bullets(validation.unmet_criteria)}"
            )

        messages = [
            Message.system(prompts.IDENTITY),
            Message.user(
                f"OBJECTIVE: {understanding.objective if understanding else goal}\n\n"
                f"WHAT HAPPENED:\n{_bullets(progress_notes[-30:])}\n\n"
                f"ARTIFACTS:\n{_bullets(artifact_lines)}\n\n"
                f"SOURCES SEEN:\n{_bullets(sources[:40])}"
                f"{validation_block}\n\n"
                f"{prompts.FINAL_ANSWER_PROMPT}"
            ),
        ]
        try:
            result, usage = await self.llm.structured(messages, FinalResult)
        except LLMError as exc:
            return (
                FinalResult(
                    success=False,
                    summary=(
                        "The task ran but the final summary could not be generated: "
                        f"{exc.message}. See the trace for what was completed."
                    ),
                    deliverables=[str(a.get("relative_path") or a.get("name")) for a in artifacts],
                    limitations=["Final summary generation failed."],
                ),
                Usage(),
            )

        if validation is not None:
            result.success = validation.goal_achieved
            if validation.unmet_criteria:
                result.unmet_criteria = validation.unmet_criteria
        return result, usage


# ---------------------------------------------------------------- helpers


def _bullets(items: list[str]) -> str:
    if not items:
        return "(none)"
    return "\n".join(f"- {item}" for item in items if item)


def _fallback_plan(goal: str) -> Plan:
    """A minimal viable plan if the planner returns nothing usable.

    The agent loop can still adapt from here; an empty plan would leave it
    with no frame at all.
    """
    return Plan(
        version=1,
        rationale="Fallback plan: the planner did not return usable steps.",
        steps=[
            PlanStep(id=1, description=f"Determine what information is needed for: {goal}"),
            PlanStep(id=2, description="Gather that information using the available tools"),
            PlanStep(id=3, description="Analyse what was gathered"),
            PlanStep(id=4, description="Produce the deliverable the user asked for"),
            PlanStep(id=5, description="Verify the objective has been met and report"),
        ],
    )


def _carry_over_completion(old: Plan, revised: Plan) -> None:
    """Mark revised steps done when they match work already completed.

    Without this, a re-plan silently re-does finished work: the model rewrites
    the same first three steps and the agent runs them again. Matching is on
    normalized description text - imperfect, but a false negative only costs a
    repeated step, while skipping it entirely would lose work.
    """
    done = {_normalize(step.description) for step in old.completed}
    for step in revised.steps:
        if _normalize(step.description) in done:
            step.status = StepStatus.DONE
            step.notes = "carried over from the previous plan"


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())[:120]
