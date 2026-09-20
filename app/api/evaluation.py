"""Evaluation endpoints: list suites, trigger a run, read reports.

Runs are started in the background and their reports written to disk, which
keeps the UI able to show the last measured numbers without re-running an
expensive suite on every page load.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.api.deps import Container, get_container
from app.evaluation.harness import EvaluationHarness
from app.evaluation.report import write_reports
from app.evaluation.schema import EvalSuite

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evaluation", tags=["evaluation"])

SUITES_DIR = Path("evaluation/suites")
REPORTS_DIR = Path("evaluation/reports")

#: Guards against two expensive suites running at once.
_run_lock = asyncio.Lock()
_run_state: dict[str, Any] = {"running": False, "suite": None, "started_at": None}


class RunEvaluationRequest(BaseModel):
    suite: str = Field(default="core.json", description="Suite filename in evaluation/suites.")
    mode: str = Field(default="offline", pattern="^(offline|live)$")
    case_ids: list[str] | None = None
    category: str | None = None


@router.get("/suites")
async def list_suites() -> dict[str, Any]:
    suites = []
    if SUITES_DIR.exists():
        for path in sorted(SUITES_DIR.glob("*.json")):
            try:
                suite = EvalSuite.load(path)
            except Exception as exc:  # pragma: no cover - malformed suite file
                suites.append({"file": path.name, "error": str(exc)})
                continue
            suites.append(
                {
                    "file": path.name,
                    "name": suite.name,
                    "description": suite.description,
                    "cases": len(suite.cases),
                    "categories": sorted({c.category for c in suite.cases}),
                }
            )
    return {"suites": suites, "status": _run_state}


@router.get("/reports")
async def list_reports() -> dict[str, Any]:
    if not REPORTS_DIR.exists():
        return {"reports": []}
    reports = []
    for path in sorted(REPORTS_DIR.glob("*.json"), reverse=True):
        if path.name == "latest.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        reports.append(
            {
                "file": path.name,
                "suite": data.get("suite"),
                "mode": data.get("mode"),
                "model": data.get("model"),
                "started_at": data.get("started_at"),
                "summary": data.get("summary", {}),
            }
        )
    return {"reports": reports[:50]}


@router.get("/reports/latest")
async def latest_report() -> dict[str, Any]:
    path = REPORTS_DIR / "latest.json"
    if not path.exists():
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "no evaluation has been run yet - run `python -m app.evaluation.cli`",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/reports/{filename}")
async def get_report(filename: str) -> dict[str, Any]:
    # Basename only: never let a path fragment escape the reports directory.
    path = REPORTS_DIR / Path(filename).name
    if not path.exists() or path.suffix != ".json":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "report not found")
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/run", status_code=status.HTTP_202_ACCEPTED)
async def run_evaluation(
    payload: RunEvaluationRequest,
    background: BackgroundTasks,
    container: Container = Depends(get_container),
) -> dict[str, Any]:
    if _run_state["running"]:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"an evaluation of '{_run_state['suite']}' is already running",
        )

    suite_path = SUITES_DIR / Path(payload.suite).name
    if not suite_path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"suite {payload.suite} not found")

    suite = EvalSuite.load(suite_path).filter(ids=payload.case_ids, category=payload.category)
    if not suite.cases:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "no cases matched the filters")

    background.add_task(_run_suite, container, suite, payload.mode)

    return {
        "accepted": True,
        "suite": suite.name,
        "mode": payload.mode,
        "cases": len(suite.cases),
        "note": "poll GET /evaluation/reports/latest for the result",
    }


async def _run_suite(container: Container, suite: EvalSuite, mode: str) -> None:
    async with _run_lock:
        _run_state.update({"running": True, "suite": suite.name, "started_at": None})
        try:
            harness = EvaluationHarness(
                container.settings,
                mode=mode,
                session_factory=container.session_factory if mode == "live" else None,
                registry=container.registry,
            )
            report = await harness.run_suite(suite)
            write_reports(report.to_dict(), REPORTS_DIR)
            logger.info("evaluation complete: %s", report.summary)
        except Exception:  # pragma: no cover
            logger.exception("evaluation run failed")
        finally:
            _run_state.update({"running": False, "suite": None, "started_at": None})
