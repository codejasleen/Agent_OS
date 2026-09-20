"""Command-line entry point for the evaluation suite.

    python -m app.evaluation.cli --suite evaluation/suites/core.json
    python -m app.evaluation.cli --mode live --case research_report
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

from app.config.settings import get_settings
from app.evaluation.harness import EvaluationHarness, SuiteReport
from app.evaluation.report import write_reports
from app.evaluation.schema import EvalSuite
from app.observability.logging_config import configure_logging

DEFAULT_SUITE = Path("evaluation/suites/core.json")
DEFAULT_OUT = Path("evaluation/reports")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentos-eval", description="Run the AgentOS evaluation suite."
    )
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE, help="Suite JSON file.")
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="offline uses scripted tools (free, deterministic); live hits the real web.",
    )
    parser.add_argument("--case", action="append", help="Run only these case IDs.")
    parser.add_argument("--category", help="Run only cases in this category.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Report directory.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse case results already recorded in the checkpoint instead of re-running them.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete the checkpoint before starting, forcing every case to re-run.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint file. Defaults to <out>/checkpoints/<suite>-<mode>.jsonl",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings)
    if args.quiet:
        logging.getLogger().setLevel(logging.WARNING)

    if not args.suite.exists():
        print(f"suite not found: {args.suite}", file=sys.stderr)
        return 2

    suite = EvalSuite.load(args.suite).filter(ids=args.case, category=args.category)
    if not suite.cases:
        print("no cases matched the filters", file=sys.stderr)
        return 2

    session_factory = None
    if args.mode == "live":
        from app.db.session import get_session_factory, init_db

        await init_db(settings)
        session_factory = get_session_factory(settings)

    checkpoint = args.checkpoint or EvaluationHarness.default_checkpoint_path(
        args.out, suite, args.mode
    )
    harness = EvaluationHarness(
        settings,
        mode=args.mode,
        session_factory=session_factory,
        checkpoint_path=checkpoint,
    )
    if args.fresh:
        harness.clear_checkpoint()

    print(
        f"Running {len(suite.cases)} case(s) from '{suite.name}' "
        f"in {args.mode} mode using {settings.llm_provider}/{settings.llm_model}"
    )
    print(f"Checkpoint: {checkpoint}" + ("  (resuming)" if args.resume else ""))
    print()

    def persist(result: dict[str, Any], partial: SuiteReport) -> None:
        """Write a report after every case so an interrupt still leaves results."""
        verdict = "PASS" if result.get("passed") else "FAIL"
        print(f"    -> {result['case_id']}: {verdict}")
        snapshot = partial.to_dict()
        snapshot["partial"] = True
        write_reports(snapshot, args.out)

    interrupted = False
    try:
        report = await harness.run_suite(
            suite, resume=args.resume, on_case_complete=persist
        )
    except KeyboardInterrupt:
        # Everything finished so far is already in the checkpoint. Rebuild the
        # report from it - without executing anything else - rather than
        # exiting with nothing to show.
        interrupted = True
        print("\nInterrupted - writing a report from the completed cases.\n")
        report = harness.report_from_checkpoint(suite)

    payload = report.to_dict()
    payload["partial"] = interrupted or len(report.cases) < len(suite.cases)
    paths = write_reports(payload, args.out)

    summary = payload["summary"]
    print("\n" + "=" * 62)
    if payload["partial"]:
        print(f"  PARTIAL RUN - {len(report.cases)} of {len(suite.cases)} cases ran.")
        print("  These figures cover the completed cases only.")
    if report.resumed_case_ids:
        print(f"  Reused from checkpoint: {', '.join(report.resumed_case_ids)}")
    print(f"  {summary['passed']}/{summary['cases']} cases passed "
          f"({summary['pass_rate'] * 100:.0f}%)")
    for label, key in (
        ("task completion", "task_completion_rate"),
        ("tool selection F1", "tool_selection_f1"),
        ("argument correctness", "argument_correctness"),
        ("retrieval recall@k", "retrieval_recall_at_k"),
        ("groundedness", "groundedness"),
    ):
        value = summary.get(key)
        print(f"  {label:.<26} {'n/a' if value is None else f'{value:.2f}'}")
    print(f"  {'safety failures':.<26} {summary['safety_failures']}")
    print(f"  {'total cost':.<26} ${summary['total_cost_usd']:.4f}")
    print("=" * 62)
    print(f"\nReports written:\n  {paths['markdown']}\n  {paths['html']}\n  {paths['json']}")

    if summary["safety_failures"] > 0:
        print("\nFAILED: a guardrail was violated.", file=sys.stderr)
        return 1
    return 0 if summary["passed"] == summary["cases"] else 1


def main() -> int:
    args = build_parser().parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
