/**
 * Thin API client. Every call returns parsed JSON or throws an Error carrying
 * the server's message, so components can surface real failures instead of
 * silently rendering empty state.
 */

async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' },
    ...options,
  })

  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      const body = await response.json()
      detail = body.detail || body.error || detail
    } catch {
      /* response had no JSON body */
    }
    throw new Error(detail)
  }

  return response.status === 204 ? null : response.json()
}

export const api = {
  health: () => request('/health'),
  config: () => request('/config'),

  createTask: (goal, context = {}) =>
    request('/tasks', { method: 'POST', body: JSON.stringify({ goal, context, start: true }) }),
  listTasks: () => request('/tasks?limit=40'),
  getTask: (id) => request(`/tasks/${id}`),
  cancelTask: (id) => request(`/tasks/${id}/cancel`, { method: 'POST' }),
  getTrace: (id, since = 0) => request(`/tasks/${id}/trace?since=${since}`),
  getArtifacts: (id) => request(`/tasks/${id}/artifacts`),
  artifactUrl: (taskId, artifactId) => `/tasks/${taskId}/artifacts/${artifactId}/download`,

  browserStatus: (id) => request(`/tasks/${id}/browser`),
  sendBrowserInput: (id, event) =>
    request(`/tasks/${id}/browser/input`, { method: 'POST', body: JSON.stringify(event) }),
  closeBrowser: (id) => request(`/tasks/${id}/browser/close`, { method: 'POST' }),
  // `stamp` busts the browser cache; the endpoint also sends no-store.
  browserFrameUrl: (id, stamp) => `/tasks/${id}/browser/screenshot?t=${stamp}`,

  approve: (taskId, approvalId, editedArguments, note = '') =>
    request(`/tasks/${taskId}/approve`, {
      method: 'POST',
      body: JSON.stringify({
        approval_id: approvalId,
        edited_arguments: editedArguments || null,
        note,
      }),
    }),
  reject: (taskId, approvalId, note = '') =>
    request(`/tasks/${taskId}/reject`, {
      method: 'POST',
      body: JSON.stringify({ approval_id: approvalId, note }),
    }),

  listDocuments: () => request('/documents'),
  documentStats: () => request('/documents/stats'),
  uploadDocument: (file, collection = 'default') => {
    const form = new FormData()
    form.append('file', file)
    form.append('collection', collection)
    return request('/documents', { method: 'POST', body: form })
  },
  deleteDocument: (id) => request(`/documents/${id}`, { method: 'DELETE' }),

  listTools: () => request('/tools'),
  permissions: () => request('/permissions'),

  latestEvaluation: () => request('/evaluation/reports/latest'),
  runEvaluation: (suite = 'core.json', mode = 'offline') =>
    request('/evaluation/run', { method: 'POST', body: JSON.stringify({ suite, mode }) }),
}

/**
 * Subscribe to a task's live trace. Returns an unsubscribe function.
 * The server replays existing events on connect, so a late subscriber still
 * sees the whole run.
 */
export function streamTask(taskId, { onEvent, onDone, onError }) {
  const source = new EventSource(`/tasks/${taskId}/stream`)

  source.addEventListener('trace', (message) => {
    try {
      onEvent?.(JSON.parse(message.data))
    } catch {
      /* ignore malformed frame */
    }
  })
  source.addEventListener('awaiting_approval', () => onDone?.('awaiting_approval'))
  source.addEventListener('done', (message) => {
    let status = 'finished'
    try {
      status = JSON.parse(message.data).status || status
    } catch {
      /* keep default */
    }
    source.close()
    onDone?.(status)
  })
  source.onerror = () => {
    // EventSource reconnects on its own; only surface a hard close.
    if (source.readyState === EventSource.CLOSED) onError?.(new Error('stream closed'))
  }

  return () => source.close()
}
