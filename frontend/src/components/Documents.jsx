import { useCallback, useRef, useState } from 'react'
import { api } from '../api'
import { POLL, usePolling } from '../usePolling'

export default function Documents() {
  const [documents, setDocuments] = useState([])
  const [stats, setStats] = useState(null)
  const [error, setError] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [over, setOver] = useState(false)
  const inputRef = useRef(null)

  const refresh = useCallback(() => {
    api.listDocuments().then(setDocuments).catch((e) => setError(e.message))
    api.documentStats().then(setStats).catch(() => {})
  }, [])

  // Ingestion is asynchronous, so poll for `pending` -> `ready`. Paused while
  // the tab is hidden.
  usePolling(refresh, POLL.documents)

  async function upload(files) {
    if (!files?.length) return
    setUploading(true)
    setError(null)
    try {
      for (const file of files) {
        await api.uploadDocument(file)
      }
      refresh()
    } catch (exc) {
      setError(exc.message)
    } finally {
      setUploading(false)
    }
  }

  return (
    <>
      <div className="panel">
        <h2>Knowledge base</h2>
        <p className="small muted" style={{ marginTop: 0 }}>
          Uploaded documents become one more tool the agent can reach for. It
          decides when retrieval is useful — a question about public facts should
          not trigger a knowledge base search.
        </p>

        <div
          className={`dropzone ${over ? 'over' : ''}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault()
            setOver(true)
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault()
            setOver(false)
            upload(Array.from(e.dataTransfer.files))
          }}
        >
          {uploading
            ? 'Uploading…'
            : 'Drop files here, or click to choose — PDF, DOCX, TXT, MD, HTML, CSV, JSON'}
        </div>
        <input
          ref={inputRef}
          type="file"
          multiple
          hidden
          accept=".pdf,.docx,.txt,.md,.markdown,.html,.htm,.csv,.json"
          onChange={(e) => upload(Array.from(e.target.files))}
        />

        {error && <p className="err small">{error}</p>}

        {stats && (
          <div className="stats" style={{ marginTop: 14 }}>
            <Stat k="Documents" v={stats.documents} />
            <Stat k="Searchable" v={stats.documents_ready} />
            <Stat k="Chunks" v={stats.chunks} />
            <Stat k="Embeddings" v={stats.embedding_provider} />
            <Stat k="Dimensions" v={stats.embedding_dim} />
          </div>
        )}
      </div>

      <div className="panel">
        <h2>Indexed documents</h2>
        {documents.length === 0 ? (
          <div className="empty">Nothing uploaded yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>File</th>
                  <th>Collection</th>
                  <th>Status</th>
                  <th>Chunks</th>
                  <th>Size</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {documents.map((document) => (
                  <tr key={document.id}>
                    <td>
                      {document.filename}
                      {document.error && (
                        <div className="err small">{document.error}</div>
                      )}
                    </td>
                    <td className="muted">{document.collection}</td>
                    <td>
                      <span
                        className={`badge ${
                          document.status === 'ready'
                            ? 'completed'
                            : document.status === 'failed'
                              ? 'failed'
                              : 'running'
                        }`}
                      >
                        {document.status}
                      </span>
                    </td>
                    <td>{document.num_chunks}</td>
                    <td className="muted">{formatBytes(document.size_bytes)}</td>
                    <td>
                      <button
                        className="btn secondary small"
                        onClick={() =>
                          api.deleteDocument(document.id).then(refresh).catch(
                            (e) => setError(e.message),
                          )
                        }
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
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

function formatBytes(bytes) {
  if (!bytes) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
