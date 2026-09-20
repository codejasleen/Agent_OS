import { api } from '../api'

export default function ResultView({ task }) {
  const result = task.result || {}
  const stats = task.stats || {}
  const usage = stats.usage || {}

  return (
    <div className="panel">
      <h2>
        Result{' '}
        <span className={`badge ${task.status}`}>{task.status.replace(/_/g, ' ')}</span>
      </h2>

      {result.summary && <p style={{ marginTop: 0 }}>{result.summary}</p>}

      {task.artifacts?.length > 0 && (
        <>
          <h4 className="muted small">Files produced</h4>
          <ul className="small">
            {task.artifacts.map((artifact) => (
              <li key={artifact.id}>
                {artifact.relative_path ? (
                  <a href={api.artifactUrl(task.id, artifact.id)} download>
                    {artifact.relative_path}
                  </a>
                ) : (
                  artifact.name
                )}
                {artifact.description && (
                  <span className="muted"> — {artifact.description}</span>
                )}
              </li>
            ))}
          </ul>
        </>
      )}

      <ListSection title="Actions taken" items={result.actions_taken} />
      <ListSection title="Sources" items={result.sources} linkify />
      <ListSection title="Limitations" items={result.limitations} className="muted" />
      <ListSection title="Unmet criteria" items={result.unmet_criteria} className="err" />

      {task.error && (
        <>
          <h4 className="muted small">Error</h4>
          <pre className="err">{task.error}</pre>
        </>
      )}

      <div className="stats" style={{ marginTop: 14 }}>
        <Stat k="Steps" v={stats.steps ?? '—'} />
        <Stat k="Tool calls" v={stats.tool_calls ?? '—'} />
        <Stat k="Re-plans" v={stats.replans ?? 0} />
        <Stat k="Errors" v={stats.errors ?? 0} />
        <Stat k="Duration" v={stats.duration_s ? `${stats.duration_s}s` : '—'} />
        <Stat
          k="Tokens"
          v={
            usage.input_tokens
              ? (usage.input_tokens + usage.output_tokens).toLocaleString()
              : '—'
          }
        />
        <Stat k="Cost" v={usage.cost_usd ? `$${usage.cost_usd.toFixed(4)}` : '—'} />
      </div>
    </div>
  )
}

function ListSection({ title, items, className = '', linkify = false }) {
  if (!items?.length) return null
  return (
    <>
      <h4 className="muted small">{title}</h4>
      <ul className={`small ${className}`}>
        {items.map((item, index) => (
          <li key={`${item}-${index}`}>
            {linkify && /^https?:\/\//.test(item) ? (
              <a href={item} target="_blank" rel="noreferrer noopener">{item}</a>
            ) : (
              item
            )}
          </li>
        ))}
      </ul>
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
