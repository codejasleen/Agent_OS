import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { POLL, usePolling } from '../usePolling'
import { useBrowserStream } from '../useBrowserStream'
import {
  clickToPayload,
  frameToPage,
  keyEventToPayload,
  mapPointToPage,
  wheelToPayload,
} from '../browserInput'

/**
 * Live, interactive view of the task's browser.
 *
 * Not a recording and not a screenshot poll: Chromium pushes frames over a
 * WebSocket via CDP screencast, and pointer/keyboard events go back up the same
 * socket to the *same* Playwright page the agent drives. One browser, one page,
 * one state - the agent's next observation sees whatever the human just did.
 *
 * The status poll is unrelated to the stream; it is a slow heartbeat for the
 * URL, title and keep-open flag shown in the chrome.
 */
export default function BrowserPanel({ taskId, live, expanded, onToggleExpand }) {
  const [status, setStatus] = useState(null)
  const [closing, setClosing] = useState(false)
  const [focused, setFocused] = useState(false)
  const canvasRef = useRef(null)

  const open = Boolean(status?.open)

  const refreshStatus = useCallback(() => {
    if (!taskId) {
      setStatus(null)
      return
    }
    api.browserStatus(taskId).then(setStatus).catch(() => setStatus(null))
  }, [taskId])

  usePolling(refreshStatus, POLL.browserStatus, { enabled: Boolean(taskId) })

  const { connected, error, deviceSize, send } = useBrowserStream(taskId, {
    enabled: open,
    canvasRef,
  })

  const interactive = connected

  // Escape leaves the expanded view, which is what everyone tries first.
  useEffect(() => {
    if (!expanded) return undefined
    const onKey = (event) => event.key === 'Escape' && onToggleExpand()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [expanded, onToggleExpand])

  // ------------------------------------------------------ human input

  /** Page coordinates for a pointer event, or null if it missed the page. */
  const pointFor = useCallback(
    (event) => {
      const canvas = canvasRef.current
      if (!canvas || !canvas.width) return null
      const framePoint = mapPointToPage(
        event.clientX,
        event.clientY,
        canvas.getBoundingClientRect(),
        { width: canvas.width, height: canvas.height },
      )
      return frameToPage(framePoint, { width: canvas.width, height: canvas.height }, deviceSize)
    },
    [deviceSize],
  )

  function onPointerDown(event) {
    if (!interactive) return
    // Take focus so keystrokes route to the page rather than the document.
    event.currentTarget.focus()
  }

  function onClick(event) {
    if (!interactive || event.detail > 1) return // let dblclick handle doubles
    const point = pointFor(event)
    if (point) send(clickToPayload(event, point))
  }

  function onDoubleClick(event) {
    if (!interactive) return
    const point = pointFor(event)
    if (point) send(clickToPayload(event, point, { double: true }))
  }

  function onContextMenu(event) {
    if (!interactive) return
    event.preventDefault() // the right-click belongs to the page, not to us
    const point = pointFor(event)
    if (point) send({ ...clickToPayload(event, point), button: 'right' })
  }

  function onMouseMove(event) {
    if (!interactive || !focused) return // hover only once the page has focus
    const point = pointFor(event)
    if (point) send({ type: 'move', x: point.x, y: point.y })
  }

  function onWheel(event) {
    if (!interactive) return
    const point = pointFor(event)
    if (point) send(wheelToPayload(event, point, deviceSize?.height))
  }

  function onKeyDown(event) {
    if (!interactive) return
    // Esc stays ours while expanded, so there is always a way back out.
    if (event.key === 'Escape' && expanded) return
    const payload = keyEventToPayload(event)
    if (!payload) return
    event.preventDefault() // keep Tab, Space and arrows off our own chrome
    send(payload)
  }

  async function closeSession() {
    setClosing(true)
    try {
      setStatus(await api.closeBrowser(taskId))
    } catch {
      /* already gone */
    } finally {
      setClosing(false)
    }
  }

  const held = open && !live && status?.keep_open

  return (
    <section className={`browser-panel ${expanded ? 'expanded' : ''}`}>
      <header className="browser-bar">
        <span className={`dot ${live ? 'live' : open ? 'held' : 'off'}`} />
        <span className="browser-url" title={status?.url || ''}>
          {status?.url || (taskId ? 'No browser session' : 'Start a task to see the browser')}
        </span>

        {held && <span className="tag held-tag">kept open</span>}
        {open && (
          <span className={`tag interactive-tag ${focused ? 'on' : ''}`}>
            {!connected ? 'Connecting…' : focused ? '● Interactive' : 'Click to interact'}
          </span>
        )}

        {open && (
          <button
            className="icon-btn"
            onClick={closeSession}
            disabled={closing}
            title="Close the browser session"
          >
            {closing ? '…' : 'Close'}
          </button>
        )}

        <button
          className="icon-btn"
          onClick={onToggleExpand}
          title={expanded ? 'Exit full screen (Esc)' : 'Expand browser'}
          aria-label={expanded ? 'Exit full screen' : 'Expand browser'}
        >
          {expanded ? '⤡ Exit' : '⤢ Expand'}
        </button>
      </header>

      <div
        className={`browser-stage ${interactive ? 'interactive' : ''} ${focused ? 'focused' : ''}`}
        tabIndex={interactive ? 0 : -1}
        role={interactive ? 'application' : undefined}
        aria-label={interactive ? 'Interactive browser view' : undefined}
        onMouseDown={onPointerDown}
        onClick={onClick}
        onDoubleClick={onDoubleClick}
        onContextMenu={onContextMenu}
        onMouseMove={onMouseMove}
        onWheel={onWheel}
        onKeyDown={onKeyDown}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
      >
        <canvas ref={canvasRef} className="browser-frame" hidden={!connected} />
        {!connected && (
          <div className="browser-idle">
            <div className="browser-idle-mark" />
            <p>
              {!taskId
                ? 'The live browser view appears here.'
                : open
                  ? 'Connecting to the browser…'
                  : 'Waiting for the browser…'}
            </p>
            <span className="muted small">
              The browser runs on the backend; this panel is its screen.
            </span>
          </div>
        )}
      </div>

      <footer className="browser-foot">
        {error ? (
          <span className="err small">{error}</span>
        ) : interactive ? (
          <span className="muted small">
            {focused
              ? 'You and the agent share this page — click, type and scroll directly.'
              : 'Click the page to take control. The agent sees your changes.'}
          </span>
        ) : (
          <span className="muted small">{status?.title || ''}</span>
        )}
      </footer>
    </section>
  )
}
