import { useCallback, useEffect, useRef, useState } from 'react'
import { api, streamTask } from '../api'
import { POLL, usePolling } from '../usePolling'
import Trace from './Trace'
import PlanView from './PlanView'
import ApprovalCard from './ApprovalCard'
import ResultView from './ResultView'
import BrowserPanel from './BrowserPanel'

/**
 * Example goals spanning every demo category. They are illustrative prompts,
 * not special-cased paths - each one goes through the same plan/decide loop.
 */
const EXAMPLES = [
  'Go to YouTube and play a lofi song.',
  'Open https://example.com, find the main heading and links, and summarise what the site is for.',
  'Research five open-source vector databases, compare licence, indexing and use case, and write comparison.md.',
  'Find five publicly listed European airlines with their country and IATA code, and save airlines.csv.',
  'Using my uploaded documents, summarise the main risks in our strategy document and save risks.md.',
  'Research the company at https://example.com, draft a personalised outreach email, and ask me before sending.',
]

const LIVE_STATUSES = ['running', 'pending']

export default function TaskConsole() {
  const [goal, setGoal] = useState('')
  const [tasks, setTasks] = useState([])
  const [activeId, setActiveId] = useState(null)
  const [task, setTask] = useState(null)
  const [events, setEvents] = useState([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [expanded, setExpanded] = useState(false)
  const [leftTab, setLeftTab] = useState('activity')
  const unsubscribe = useRef(null)

  const refreshTasks = useCallback(() => {
    api.listTasks().then(setTasks).catch(() => {})
  }, [])

  // Periodic snapshot of the task list. Live progress for the selected task
  // arrives on the SSE stream below, so this can be infrequent.
  usePolling(refreshTasks, POLL.tasks)

  // Reconnect the live stream whenever the selected task changes.
  useEffect(() => {
    unsubscribe.current?.()
    unsubscribe.current = null
    setEvents([])
    if (!activeId) {
      setTask(null)
      return
    }

    let cancelled = false
    api.getTask(activeId).then((detail) => !cancelled && setTask(detail)).catch(() => {})

    unsubscribe.current = streamTask(activeId, {
      onEvent: (event) =>
        setEvents((current) =>
          current.some((e) => e.seq === event.seq)
            ? current
            : [...current, event].sort((a, b) => a.seq - b.seq),
        ),
      onDone: () => {
        api.getTask(activeId).then(setTask).catch(() => {})
        refreshTasks()
      },
      onError: () => {},
    })

    return () => {
      cancelled = true
      unsubscribe.current?.()
    }
  }, [activeId, refreshTasks])

  // An approval request arriving on the stream should surface immediately.
  useEffect(() => {
    const last = events[events.length - 1]
    if (!last || !activeId) return
    if (['approval_requested', 'task_paused', 'approval_resolved', 'task_completed',
         'task_failed'].includes(last.type)) {
      api.getTask(activeId).then(setTask).catch(() => {})
    }
  }, [events, activeId])

  async function run(event) {
    event?.preventDefault()
    const trimmed = goal.trim()
    if (!trimmed || busy) return

    setBusy(true)
    setError(null)
    try {
      const created = await api.createTask(trimmed)
      setGoal('')
      setActiveId(created.id)
      setLeftTab('activity')
      refreshTasks()
    } catch (exc) {
      setError(exc.message)
    } finally {
      setBusy(false)
    }
  }

  async function onDecision() {
    const detail = await api.getTask(activeId)
    setTask(detail)
    refreshTasks()
  }

  const running = Boolean(task && LIVE_STATUSES.includes(task.status))
  const pendingApproval = task?.pending_approvals?.[0]

  return (
    <div className={`console ${expanded ? 'browser-expanded' : ''}`}>
      {/* ------------------------------------------------ left: the task */}
      <aside className="console-left">
        <form className="composer" onSubmit={run}>
          <textarea
            rows={3}
            value={goal}
            placeholder="Give the agent a high-level objective. It will work out the steps itself."
            onChange={(e) => setGoal(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) run(e)
            }}
          />
          <div className="composer-actions">
            <button className="btn" type="submit" disabled={busy || !goal.trim()}>
              {busy ? 'Starting…' : 'Run agent'}
            </button>
            <span className="muted small">⌘/Ctrl + Enter</span>
            {running && (
              <button
                className="btn secondary"
                type="button"
                onClick={() => api.cancelTask(task.id).then(onDecision)}
              >
                Stop
              </button>
            )}
          </div>
          {error && <div className="err small">{error}</div>}
        </form>

        {!activeId && (
          <div className="examples">
            {EXAMPLES.map((example) => (
              <button key={example} type="button" onClick={() => setGoal(example)} title={example}>
                {example.length > 68 ? `${example.slice(0, 68)}…` : example}
              </button>
            ))}
          </div>
        )}

        {task && (
          <div className="active-goal">
            <span className={`badge ${task.status}`}>{task.status.replace(/_/g, ' ')}</span>
            <p>{task.goal}</p>
          </div>
        )}

        {pendingApproval && (
          <ApprovalCard
            taskId={task.id}
            approval={pendingApproval}
            onDecision={onDecision}
          />
        )}

        <nav className="subtabs">
          {[
            { id: 'activity', label: 'Activity' },
            { id: 'plan', label: 'Plan' },
            { id: 'result', label: 'Result' },
            { id: 'history', label: 'History' },
          ].map((entry) => (
            <button
              key={entry.id}
              className={leftTab === entry.id ? 'active' : ''}
              onClick={() => setLeftTab(entry.id)}
            >
              {entry.label}
            </button>
          ))}
        </nav>

        <div className="console-scroll">
          {leftTab === 'activity' &&
            (activeId ? (
              <Trace events={events} />
            ) : (
              <div className="empty">Start a task to watch the agent work.</div>
            ))}

          {leftTab === 'plan' &&
            (task ? (
              <PlanView plan={task.plan} understanding={task.understanding} />
            ) : (
              <div className="empty">No plan yet.</div>
            ))}

          {leftTab === 'result' &&
            (task?.result ? (
              <ResultView task={task} />
            ) : (
              <div className="empty">The result appears here when the task finishes.</div>
            ))}

          {leftTab === 'history' &&
            (tasks.length === 0 ? (
              <div className="empty">No tasks yet.</div>
            ) : (
              <div className="task-list">
                {tasks.map((entry) => (
                  <button
                    key={entry.id}
                    className={`task-item ${entry.id === activeId ? 'active' : ''}`}
                    onClick={() => setActiveId(entry.id)}
                  >
                    <span className="goal">{entry.goal}</span>
                    <span className={`badge ${entry.status}`}>
                      {entry.status.replace(/_/g, ' ')}
                    </span>
                  </button>
                ))}
              </div>
            ))}
        </div>
      </aside>

      {/* -------------------------------------------- right: the browser */}
      <BrowserPanel
        taskId={activeId}
        live={running}
        expanded={expanded}
        onToggleExpand={() => setExpanded((value) => !value)}
      />
    </div>
  )
}
