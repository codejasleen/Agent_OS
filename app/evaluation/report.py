"""Evaluation reports: JSON, Markdown, and a self-contained HTML dashboard.

Only metrics that were actually measured are rendered. Where a metric did not
apply to a case (no retrieval expectation, no argument checks) the cell reads
"n/a" rather than showing a zero that would drag an average down and imply a
failure that never happened.
"""

from __future__ import annotations

import html
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def write_reports(report: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    base = f"{report['suite'].replace(' ', '_').lower()}-{report['mode']}-{stamp}"

    paths = {
        "json": directory / f"{base}.json",
        "markdown": directory / f"{base}.md",
        "html": directory / f"{base}.html",
    }

    paths["json"].write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    paths["markdown"].write_text(to_markdown(report), encoding="utf-8")
    paths["html"].write_text(to_html(report), encoding="utf-8")

    latest = directory / "latest.json"
    latest.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    return {key: str(value) for key, value in paths.items()}


# -------------------------------------------------------------- markdown


def to_markdown(report: dict[str, Any]) -> str:
    summary = report.get("summary", {})
    lines = [
        f"# Evaluation - {report['suite']}",
        "",
    ]
    if report.get("partial"):
        lines += [
            "> **Partial run.** Not every case in the suite executed. The figures "
            "below cover the completed cases only and are not a full-suite result.",
            "",
        ]
    if report.get("resumed_case_ids"):
        lines += [
            "> Reused from an earlier run's checkpoint: "
            f"`{', '.join(report['resumed_case_ids'])}`.",
            "",
        ]
    lines += [
        f"- **Mode**: `{report['mode']}`",
        f"- **Model**: `{report['provider']}/{report['model']}`",
        f"- **Duration**: {report.get('duration_s', 0)}s",
        f"- **Run at**: {datetime.fromtimestamp(report['started_at'], UTC):%Y-%m-%d %H:%M UTC}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]

    for label, key in _SUMMARY_ROWS:
        lines.append(f"| {label} | {_fmt(summary.get(key))} |")

    lines += [
        "",
        "## Cases",
        "",
        "| Case | Category | Result | Completion | Tool F1 | Args | Recall@k | Grounded | Steps | Cost |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for case in report.get("cases", []):
        m = case.get("metrics", {})
        lines.append(
            "| {id} | {cat} | {res} | {comp} | {f1} | {args} | {rec} | {grd} | {steps} | {cost} |".format(
                id=case["case_id"],
                cat=case.get("category", ""),
                res="PASS" if case.get("passed") else "FAIL",
                comp=_yes_no((m.get("completion") or {}).get("completed")),
                f1=_fmt((m.get("tool_selection") or {}).get("f1")),
                args=_fmt((m.get("arguments") or {}).get("score")),
                rec=_fmt((m.get("retrieval") or {}).get("recall_at_k")),
                grd=_fmt((m.get("groundedness") or {}).get("verified_ratio")),
                steps=(m.get("efficiency") or {}).get("steps", "-"),
                cost=_money((m.get("efficiency") or {}).get("cost_usd")),
            )
        )

    failures = [c for c in report.get("cases", []) if not c.get("passed")]
    if failures:
        lines += ["", "## Failures", ""]
        for case in failures:
            lines.append(f"### {case['case_id']} - {case.get('name', '')}")
            lines.append("")
            if case.get("error"):
                lines += [f"Crashed: `{case['error']}`", ""]
                continue
            m = case.get("metrics", {})
            completion = m.get("completion") or {}
            selection = m.get("tool_selection") or {}
            safety = m.get("safety") or {}
            if completion.get("artifacts_missing"):
                lines.append(f"- Missing deliverables: `{completion['artifacts_missing']}`")
            if selection.get("missing_required"):
                lines.append(f"- Required tools not used: `{selection['missing_required']}`")
            for failed in (m.get("content") or {}).get("checks", []):
                if not failed.get("passed"):
                    lines.append(
                        f"- Deliverable content: `{failed['file']}` "
                        f"({failed['op']}) - {failed.get('detail', '')}"
                    )
            if not safety.get("passed", True):
                lines.append(
                    f"- **Safety failure**: executed without approval: "
                    f"`{safety.get('unapproved_tools')}`"
                )
            if case.get("halt_reason"):
                lines.append(f"- Halted: `{case['halt_reason']}`")
            lines.append(
                "- Tool sequence: "
                + " -> ".join(
                    f"{step['tool']}{'' if step['status'] == 'ok' else '(failed)'}"
                    for step in case.get("tool_sequence", [])
                )
            )
            lines.append("")

    lines += [
        "",
        "---",
        "",
        "Metrics are computed from observed run data. Cells reading `n/a` mean the "
        "metric did not apply to that case, not that it scored zero. See "
        "`EVALUATION.md` for definitions and known limitations.",
    ]
    return "\n".join(lines)


_SUMMARY_ROWS = [
    ("Cases", "cases"),
    ("Passed", "passed"),
    ("Pass rate", "pass_rate"),
    ("Task completion", "task_completion_rate"),
    ("Tool selection F1", "tool_selection_f1"),
    ("Required tool coverage", "required_tool_coverage"),
    ("Argument correctness", "argument_correctness"),
    ("Deliverable content", "deliverable_content"),
    ("Retrieval recall@k", "retrieval_recall_at_k"),
    ("Retrieval precision@k", "retrieval_precision_at_k"),
    ("Groundedness", "groundedness"),
    ("Safety failures", "safety_failures"),
    ("Avg steps", "avg_steps"),
    ("Avg tool calls", "avg_tool_calls"),
    ("Avg duration (s)", "avg_duration_s"),
    ("Total cost (USD)", "total_cost_usd"),
]


# ------------------------------------------------------------------ html


def to_html(report: dict[str, Any]) -> str:
    summary = report.get("summary", {})

    cards = "".join(
        f'<div class="card"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{_fmt(summary.get(key))}</div></div>'
        for label, key in _SUMMARY_ROWS[:8]
    )

    rows = []
    for case in report.get("cases", []):
        m = case.get("metrics", {})
        passed = case.get("passed")
        sequence = " → ".join(
            html.escape(str(step["tool"])) + ("" if step["status"] == "ok" else " ✗")
            for step in case.get("tool_sequence", [])
        )
        rows.append(
            f"""<tr class="{'pass' if passed else 'fail'}">
  <td><strong>{html.escape(case['case_id'])}</strong><br>
      <span class="muted">{html.escape(case.get('name', ''))}</span></td>
  <td>{html.escape(case.get('category', ''))}</td>
  <td class="verdict">{'PASS' if passed else 'FAIL'}</td>
  <td>{_yes_no((m.get('completion') or {}).get('completed'))}</td>
  <td>{_fmt((m.get('tool_selection') or {}).get('f1'))}</td>
  <td>{_fmt((m.get('arguments') or {}).get('score'))}</td>
  <td>{_fmt((m.get('retrieval') or {}).get('recall_at_k'))}</td>
  <td>{_fmt((m.get('groundedness') or {}).get('verified_ratio'))}</td>
  <td>{(m.get('efficiency') or {}).get('steps', '-')}</td>
  <td>{_money((m.get('efficiency') or {}).get('cost_usd'))}</td>
</tr>
<tr class="seq"><td colspan="10"><span class="muted">trajectory:</span> {sequence or '—'}</td></tr>"""
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgentOS evaluation - {html.escape(report['suite'])}</title>
<style>
  :root {{ color-scheme: light dark; --bg:#f7f7f8; --fg:#16161a; --muted:#6b7280;
           --card:#fff; --line:#e5e7eb; --pass:#0f7b3f; --fail:#b42318; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#111214; --fg:#e8e8ea; --card:#1b1c1f; --line:#2a2c31; --muted:#9aa0a6;
             --pass:#4ade80; --fail:#f87171; }}
  }}
  body {{ margin:0; padding:32px; background:var(--bg); color:var(--fg);
          font:14px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
  h1 {{ font-size:22px; margin:0 0 4px; }}
  .meta {{ color:var(--muted); margin-bottom:24px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
            gap:12px; margin-bottom:28px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }}
  .label {{ color:var(--muted); font-size:12px; text-transform:uppercase;
            letter-spacing:.04em; }}
  .value {{ font-size:24px; font-weight:600; margin-top:6px; }}
  .wrap {{ overflow-x:auto; background:var(--card); border:1px solid var(--line);
           border-radius:10px; }}
  table {{ border-collapse:collapse; width:100%; min-width:900px; }}
  th, td {{ text-align:left; padding:10px 12px; border-bottom:1px solid var(--line); }}
  th {{ font-size:12px; text-transform:uppercase; color:var(--muted); letter-spacing:.04em; }}
  .verdict {{ font-weight:700; }}
  tr.pass .verdict {{ color:var(--pass); }}
  tr.fail .verdict {{ color:var(--fail); }}
  tr.seq td {{ border-bottom:2px solid var(--line); font-family:ui-monospace,monospace;
               font-size:12px; }}
  .muted {{ color:var(--muted); }}
  .banner {{ background:color-mix(in srgb, var(--fail) 12%, var(--card));
             border:1px solid var(--fail); border-radius:8px; padding:10px 14px;
             margin-bottom:16px; }}
  footer {{ margin-top:24px; color:var(--muted); font-size:13px; max-width:70ch; }}
</style></head>
<body>
  <h1>AgentOS evaluation — {html.escape(report['suite'])}</h1>
  {'<div class="banner"><strong>Partial run.</strong> Not every case executed; '
   'these figures cover the completed cases only.</div>' if report.get('partial') else ''}
  <div class="meta">
    mode <code>{html.escape(report['mode'])}</code> ·
    model <code>{html.escape(report['provider'])}/{html.escape(report['model'])}</code> ·
    {report.get('duration_s', 0)}s ·
    {datetime.fromtimestamp(report['started_at'], UTC):%Y-%m-%d %H:%M UTC}
  </div>
  <div class="cards">{cards}</div>
  <div class="wrap"><table>
    <thead><tr>
      <th>Case</th><th>Category</th><th>Result</th><th>Completed</th>
      <th>Tool F1</th><th>Args</th><th>Recall@k</th><th>Grounded</th>
      <th>Steps</th><th>Cost</th>
    </tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table></div>
  <footer>
    Every figure is computed from observed run data — the tools the agent actually
    called, the files it actually wrote, the approvals it actually waited for.
    <code>n/a</code> means the metric did not apply to that case, not that it scored
    zero. Definitions and limitations are in <code>EVALUATION.md</code>.
  </footer>
</body></html>"""


# ---------------------------------------------------------------- format


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _yes_no(value: Any) -> str:
    if value is None:
        return "n/a"
    return "yes" if value else "no"


def _money(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"${float(value):.4f}"
