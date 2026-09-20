import { useCallback, useState } from 'react'
import { api } from './api'
import { POLL, usePolling } from './usePolling'
import TaskConsole from './components/TaskConsole'
import Documents from './components/Documents'
import ToolsView from './components/ToolsView'
import EvaluationView from './components/EvaluationView'

/**
 * The agent view is the product; these three are inspection surfaces for it -
 * what it can read, what it is allowed to do, how well it does it. Grouping
 * them as secondary navigation says so. Every route and component is unchanged;
 * only their billing is.
 */
const SECONDARY = [
  { id: 'knowledge', label: 'Knowledge' },
  { id: 'tools', label: 'Tools' },
  { id: 'evaluation', label: 'Evaluation' },
]

export default function App() {
  const [tab, setTab] = useState('agent')
  const [health, setHealth] = useState(null)

  const loadHealth = useCallback(
    () => api.health().then(setHealth).catch(() => setHealth(null)),
    [],
  )
  usePolling(loadHealth, POLL.health)

  return (
    <div className={`app ${tab === 'agent' ? 'wide' : ''}`}>
      <header className="topbar">
        {/* The wordmark returns to the agent view, as a product's does. */}
        <button
          className="brand"
          onClick={() => setTab('agent')}
          aria-current={tab === 'agent' ? 'page' : undefined}
          title="Back to the agent"
        >
          AgentOS
        </button>
        <span className="tag hide-narrow">Multi-tool autonomous task agent</span>
        <span className="spacer" />
        {health ? (
          <>
            <span className="tag hide-narrow">{health.provider} / {health.model}</span>
            <span className="tag hide-narrow">{health.tools} tools</span>
            <span className={`badge ${health.status === 'ok' ? 'completed' : 'failed'}`}>
              {health.status === 'ok' ? 'connected' : health.database}
            </span>
          </>
        ) : (
          <span className="badge failed">API unreachable</span>
        )}

        <nav className="segmented" aria-label="Inspect">
          {SECONDARY.map((entry) => (
            <button
              key={entry.id}
              className={tab === entry.id ? 'active' : ''}
              aria-current={tab === entry.id ? 'page' : undefined}
              // Clicking the active segment returns to the agent, so there is
              // always a way back without a dedicated "Agent" button.
              onClick={() => setTab(tab === entry.id ? 'agent' : entry.id)}
            >
              {entry.label}
            </button>
          ))}
        </nav>
      </header>

      {tab === 'agent' ? (
        <TaskConsole />
      ) : (
        <div className="app-scroll">
          {tab === 'knowledge' && <Documents />}
          {tab === 'tools' && <ToolsView />}
          {tab === 'evaluation' && <EvaluationView />}
        </div>
      )}
    </div>
  )
}
