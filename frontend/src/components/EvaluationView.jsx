import { useCallback, useEffect, useState } from 'react'
import { api } from '../api'

const SUMMARY_ROWS = [
  ['Pass rate', 'pass_rate'],
  ['Task completion', 'task_completion_rate'],
  ['Tool selection F1', 'tool_selection_f1'],
  ['Required tool coverage', 'required_tool_coverage'],
  ['Argument correctness', 'argument_correctness'],
  ['Retrieval recall@k', 'retrieval_recall_at_k'],
  ['Groundedness', 'groundedness'],
  ['Safety failures', 'safety_failures'],
]

export default function EvaluationView() {
  const [report, setReport] = useState(null)
  const [error, setError] = useState(null)
  const [running, setRunning] = useState(false)

  const load = useCallback(() => {
    api
      .latestEvaluation()
      .then((data) => {
        setReport(data)
        setError(null)
      })
      .catch((exc) => setError(exc.message))
  }, [])

  useEffect(() => {
    load()
  }, [load])

  // While a run is in flight, poll for the report it will write.
  useEffect(() => {
    if (!running) return undefined
    const timer = setInterval(() => {
      api
        .latestEvaluation()
        .then((data) => {
          if (!report || data.started_at !== report.started_at) {
            setReport(data)
            setRunning(false)
          }
        })
        .catch(() => {})
    }, 5000)
    return () => clearInterval(timer)
  }, [running, report])

  async function start(mode) {
    setRunning(true)
    setError(null)
    try {
      await api.runEvaluation('core.json', mode)
    } catch (exc) {
      setError(exc.message)
      setRunning(false)
    }
  }

  return (
    <>
      <div className="panel">
        <h2>Evaluation</h2>
        <p className="small muted" style={{ marginTop: 0 }}>
          The benchmark runs the real agent graph against scripted tools
          (offline) or the real world (live). Every figure below is computed
          from observed run data — the tools the agent actually called, the
          files it actually wrote, the approvals it actually waited for.
          <code> n/a</code> means the metric did not apply to a case, not that it
          scored zero.
        </p>
        <div className="row">
          <button className="btn" disabled={running} onClick={() => start('offline')}>
            {running ? 'Running…' : 'Run offline suite'}
          </button>
          <button className="btn secondary" disabled={running} onClick={() => start('live')}>
            Run live suite
          </button>
          <button className="btn secondary" onClick={load}>
            Refresh
          </button>
        </div>
        {error && <p className="err small">{error}</p>}
      </div>

      {report && (
        <>
          <div className="panel">
            <h2>
              {report.suite} — {report.mode} — {report.provider}/{report.model}
            </h2>
            <div className="stats">
              <Stat k="Cases" v={report.summary.cases} />
              <Stat k="Passed" v={report.summary.passed} />
              {SUMMARY_ROWS.map(([label, key]) => (
                <Stat key={key} k={label} v={format(report.summary[key])} />
              ))}
              <Stat k="Total cost" v={`$${(report.summary.total_cost_usd ?? 0).toFixed(4)}`} />
              <Stat k="Duration" v={`${report.duration_s}s`} />
            </div>
          </div>

          <div className="panel">
            <h2>Cases</h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Case</th>
                    <th>Category</th>
                    <th>Result</th>
                    <th>Completed</th>
                    <th>Tool F1</th>
                    <th>Args</th>
                    <th>Recall@k</th>
                    <th>Steps</th>
                    <th>Trajectory</th>
                  </tr>
                </thead>
                <tbody>
                  {report.cases.map((entry) => {
                    const m = entry.metrics || {}
                    return (
                      <tr key={entry.case_id}>
                        <td>
                          <strong>{entry.case_id}</strong>
                          <div className="muted small">{entry.name}</div>
                          {entry.error && <div className="err small">{entry.error}</div>}
                        </td>
                        <td className="muted small">{entry.category}</td>
                        <td>
                          <span className={`badge ${entry.passed ? 'completed' : 'failed'}`}>
                            {entry.passed ? 'PASS' : 'FAIL'}
                          </span>
                        </td>
                        <td>{yesNo(m.completion?.completed)}</td>
                        <td>{format(m.tool_selection?.f1)}</td>
                        <td>{format(m.arguments?.score)}</td>
                        <td>{format(m.retrieval?.recall_at_k)}</td>
                        <td>{m.efficiency?.steps ?? '—'}</td>
                        <td className="small muted">
                          {(entry.tool_sequence || [])
                            .map((step) => step.tool + (step.status === 'ok' ? '' : ' ✗'))
                            .join(' → ') || '—'}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </>
  )
}

function Stat({ k, v }) {
  return (
    <div className="stat">
      <div className="k">{k}</div>
      <div className="v">{v}</div>
    </div>
  )
}

function format(value) {
  if (value === null || value === undefined) return 'n/a'
  if (typeof value === 'number') return Number.isInteger(value) ? value : value.toFixed(2)
  return String(value)
}

function yesNo(value) {
  if (value === null || value === undefined) return 'n/a'
  return value ? 'yes' : 'no'
}
