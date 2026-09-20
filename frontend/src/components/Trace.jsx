import { useEffect, useRef } from 'react'

/**
 * The agent trace. Each row answers, when expanded:
 *   why was this tool selected, what arguments were passed, what came back.
 * That is the difference between an agent you can debug and one you can only
 * watch.
 */

const ICONS = {
  task_created: '•',
  task_started: '▸',
  understanding: '◎',
  plan_created: '☰',
  plan_updated: '☰',
  decision: '→',
  policy_check: '🛡',
  policy_blocked: '⛔',
  tool_start: '⋯',
  tool_result: '✓',
  tool_error: '✕',
  tool_retry: '↻',
  observation: '👁',
  human_input: '🖱',
  approval_requested: '⏸',
  approval_resolved: '▶',
  replan: '⟳',
  validation: '⚖',
  task_paused: '⏸',
  task_completed: '✔',
  task_failed: '✖',
  task_cancelled: '⊘',
  node_enter: '·',
  log: '·',
}

// Low-signal rows are hidden: a trace nobody reads is not observability.
const HIDDEN = new Set(['node_enter', 'log', 'tool_start', 'policy_check'])

export default function Trace({ events }) {
  const endRef = useRef(null)
  const visible = events.filter((event) => !HIDDEN.has(event.type))

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }, [events.length])

  if (visible.length === 0) {
    return <div className="empty">Waiting for the first event…</div>
  }

  return (
    <div className="trace">
      {visible.map((event) => (
        <TraceEvent key={event.seq} event={event} />
      ))}
      <div ref={endRef} />
    </div>
  )
}

function TraceEvent({ event }) {
  const hasDetail =
    event.reasoning || event.tool_args || event.tool_result || event.data || event.error

  const tokens = event.output_tokens ? event.input_tokens + event.output_tokens : null

  return (
    // `data-kind` drives the coloured left edge: the row's own status is what
    // you scan for, so it should be readable without parsing the text.
    <details className={`event ${event.level}`} data-kind={event.type}>
      <summary>
        <span className="icon">{ICONS[event.type] ?? '·'}</span>
        <span className="label">
          {event.tool_name && <code className="tool">{event.tool_name}</code>}
          <span className="text">{event.message || event.type}</span>
        </span>
        <span className="meta">
          {event.latency_ms ? <span className="num">{formatMs(event.latency_ms)}</span> : null}
          {tokens ? <span className="num">{tokens.toLocaleString()} tok</span> : null}
        </span>
      </summary>

      {hasDetail && (
        <div className="detail">
          {event.reasoning && (
            <>
              <h4>Why this action</h4>
              <p className="small" style={{ margin: 0 }}>{event.reasoning}</p>
            </>
          )}
          {event.tool_args && (
            <>
              <h4>Arguments passed</h4>
              <pre>{JSON.stringify(event.tool_args, null, 2)}</pre>
            </>
          )}
          {event.tool_result && (
            <>
              <h4>Result</h4>
              <pre>{summarise(event.tool_result)}</pre>
            </>
          )}
          {event.error && (
            <>
              <h4>Error</h4>
              <pre className="err">{JSON.stringify(event.error, null, 2)}</pre>
            </>
          )}
          {event.data && (
            <>
              <h4>Data</h4>
              <pre>{JSON.stringify(event.data, null, 2)}</pre>
            </>
          )}
          <h4>Metadata</h4>
          <p className="small muted" style={{ margin: 0 }}>
            step {event.seq} · node <code>{event.node || '—'}</code> ·{' '}
            {new Date(event.ts).toLocaleTimeString()}
            {event.attempt > 1 ? ` · attempt ${event.attempt}` : ''}
            {event.cost_usd ? ` · $${event.cost_usd.toFixed(5)}` : ''}
          </p>
        </div>
      )}
    </details>
  )
}

function summarise(result) {
  // Screenshots and long payloads are elided; the point is legibility.
  const copy = { ...result }
  if (copy.images) delete copy.images
  const text = JSON.stringify(copy, null, 2)
  return text.length > 4000 ? `${text.slice(0, 4000)}\n… [truncated]` : text
}

function formatMs(ms) {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`
}
