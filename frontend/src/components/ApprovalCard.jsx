import { useState } from 'react'
import { api } from '../api'

/**
 * The human-in-the-loop gate.
 *
 * The user sees exactly what will happen and can approve it, edit it first, or
 * reject it. Editing sends revised arguments back into the graph, so "approve
 * but change the subject line" is a first-class outcome rather than a
 * cancel-and-start-over.
 */
export default function ApprovalCard({ taskId, approval, onDecision }) {
  const preview = approval.preview || {}
  const isEmail = preview.type === 'email'

  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(() => ({ ...approval.tool_args }))
  const [draftText, setDraftText] = useState(() =>
    JSON.stringify(approval.tool_args, null, 2),
  )
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  async function decide(action) {
    setBusy(true)
    setError(null)
    try {
      if (action === 'reject') {
        await api.reject(taskId, approval.id, note)
      } else {
        await api.approve(taskId, approval.id, editing ? draft : null, note)
      }
      await onDecision()
    } catch (exc) {
      setError(exc.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="approval">
      <h3>Action requires approval</h3>
      <div className="why">
        The agent wants to run <code>{approval.tool_name}</code>. {approval.reason}
      </div>

      {isEmail ? (
        <>
          <Field
            label="To"
            value={
              editing
                ? (draft.to || []).join(', ')
                : (preview.to || []).join(', ')
            }
            editing={editing}
            onChange={(value) =>
              setDraft({
                ...draft,
                to: value.split(',').map((v) => v.trim()).filter(Boolean),
              })
            }
          />
          {(preview.cc?.length > 0 || editing) && (
            <Field
              label="Cc"
              value={
                editing ? (draft.cc || []).join(', ') : (preview.cc || []).join(', ')
              }
              editing={editing}
              onChange={(value) =>
                setDraft({
                  ...draft,
                  cc: value.split(',').map((v) => v.trim()).filter(Boolean),
                })
              }
            />
          )}
          <Field
            label="Subject"
            value={editing ? draft.subject : preview.subject}
            editing={editing}
            onChange={(value) => setDraft({ ...draft, subject: value })}
          />
          <div className="field">
            <label>Body</label>
            {editing ? (
              <textarea
                rows={12}
                value={draft.body || ''}
                onChange={(e) => setDraft({ ...draft, body: e.target.value })}
              />
            ) : (
              <pre style={{ whiteSpace: 'pre-wrap' }}>{preview.body}</pre>
            )}
          </div>
        </>
      ) : (
        <div className="field">
          <label>Arguments</label>
          {editing ? (
            <textarea
              rows={12}
              value={draftText}
              onChange={(e) => {
                setDraftText(e.target.value)
                try {
                  setDraft(JSON.parse(e.target.value))
                  setError(null)
                } catch {
                  setError('Arguments must be valid JSON')
                }
              }}
            />
          ) : (
            <pre>{JSON.stringify(approval.tool_args, null, 2)}</pre>
          )}
          {preview.confirmation && (
            <p className="small" style={{ marginBottom: 0 }}>
              {preview.confirmation}
            </p>
          )}
        </div>
      )}

      <div className="field">
        <label>Note to the agent (optional)</label>
        <input
          type="text"
          value={note}
          placeholder="e.g. too formal, or wrong contact"
          onChange={(e) => setNote(e.target.value)}
        />
      </div>

      {error && <p className="err small">{error}</p>}

      <div className="row">
        <button
          className="btn ok"
          disabled={busy || (editing && error)}
          onClick={() => decide('approve')}
        >
          {editing ? 'Save & approve' : 'Approve'}
        </button>
        <button
          className="btn secondary"
          disabled={busy}
          onClick={() => {
            setEditing(!editing)
            setError(null)
          }}
        >
          {editing ? 'Cancel edit' : 'Edit'}
        </button>
        <button className="btn danger" disabled={busy} onClick={() => decide('reject')}>
          Reject
        </button>
        <span className="muted small">Risk: {approval.risk}</span>
      </div>
    </div>
  )
}

function Field({ label, value, editing, onChange }) {
  return (
    <div className="field">
      <label>{label}</label>
      {editing ? (
        <input type="text" value={value || ''} onChange={(e) => onChange(e.target.value)} />
      ) : (
        <div>{value || <span className="muted">—</span>}</div>
      )}
    </div>
  )
}
