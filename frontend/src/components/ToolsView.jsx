import { useEffect, useState } from 'react'
import { api } from '../api'

/**
 * The tool catalogue and the enforced permission table.
 *
 * This is rendered from the same table the PolicyEngine enforces, not from a
 * hardcoded list — a guardrail you cannot inspect is a guardrail you cannot
 * trust.
 */
export default function ToolsView() {
  const [tools, setTools] = useState([])
  const [permissions, setPermissions] = useState(null)
  const [error, setError] = useState(null)
  const [expanded, setExpanded] = useState(null)

  useEffect(() => {
    api.listTools().then(setTools).catch((e) => setError(e.message))
    api.permissions().then(setPermissions).catch(() => {})
  }, [])

  const grouped = tools.reduce((accumulator, tool) => {
    ;(accumulator[tool.category] ||= []).push(tool)
    return accumulator
  }, {})

  return (
    <>
      <div className="panel">
        <h2>Permission model</h2>
        {permissions ? (
          <>
            <div className="stats">
              <Stat k="Automatic" v={permissions.counts.auto} />
              <Stat k="Needs approval" v={permissions.counts.approval} />
              <Stat k="Blocked" v={permissions.counts.blocked} />
              <Stat k="Overrides" v={Object.keys(permissions.overrides || {}).length} />
            </div>
            <p className="small muted" style={{ marginBottom: 0 }}>
              {permissions.note}
            </p>
          </>
        ) : (
          <div className="muted small">Loading…</div>
        )}
        {error && <p className="err small">{error}</p>}
      </div>

      {Object.keys(grouped)
        .sort()
        .map((category) => (
          <div className="panel" key={category}>
            <h2>{category}</h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Tool</th>
                    <th>Permission</th>
                    <th>Risk</th>
                    <th>Side effect</th>
                    <th>What it does</th>
                  </tr>
                </thead>
                <tbody>
                  {grouped[category].map((tool) => (
                    <>
                      <tr
                        key={tool.name}
                        style={{ cursor: 'pointer' }}
                        onClick={() =>
                          setExpanded(expanded === tool.name ? null : tool.name)
                        }
                      >
                        <td>
                          <code>{tool.name}</code>
                        </td>
                        <td>
                          <span className={`badge ${tool.permission}`}>
                            {tool.permission}
                          </span>
                        </td>
                        <td className="muted">{tool.risk}</td>
                        <td className="muted">{tool.side_effect ? 'yes' : 'no'}</td>
                        <td className="small">
                          {tool.description.split('\n')[0]}
                        </td>
                      </tr>
                      {expanded === tool.name && (
                        <tr key={`${tool.name}-detail`}>
                          <td colSpan={5}>
                            <p className="small" style={{ whiteSpace: 'pre-wrap' }}>
                              {tool.description}
                            </p>
                            <h4 className="muted small">Input schema</h4>
                            <pre>{JSON.stringify(tool.parameters, null, 2)}</pre>
                          </td>
                        </tr>
                      )}
                    </>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ))}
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
