const MARKS = { done: '✓', in_progress: '◐', failed: '✕', skipped: '–', pending: '○' }

export default function PlanView({ plan, understanding }) {
  if (!plan?.steps?.length) {
    return <div className="muted small">The agent is still analysing the objective…</div>
  }

  const done = plan.steps.filter((step) => step.status === 'done').length

  return (
    <>
      {understanding?.objective && (
        <p className="small" style={{ marginTop: 0 }}>
          <strong>Objective:</strong> {understanding.objective}
        </p>
      )}

      <ul className="plan">
        {plan.steps.map((step) => (
          <li key={step.id} className={step.status}>
            <span className={`mark ${step.status}`}>{MARKS[step.status] ?? '○'}</span>
            <span className="text">
              {step.description}
              {step.notes && <span className="muted small"> — {step.notes}</span>}
            </span>
          </li>
        ))}
      </ul>

      <p className="muted small" style={{ marginBottom: 0 }}>
        {done} of {plan.steps.length} steps complete
        {plan.version > 1 && ` · plan revised ${plan.version - 1}×`}
      </p>

      {understanding?.success_criteria?.length > 0 && (
        <details style={{ marginTop: 10 }}>
          <summary className="muted small" style={{ cursor: 'pointer' }}>
            Success criteria
          </summary>
          <ul className="small muted" style={{ marginBottom: 0 }}>
            {understanding.success_criteria.map((criterion) => (
              <li key={criterion}>{criterion}</li>
            ))}
          </ul>
        </details>
      )}
    </>
  )
}
