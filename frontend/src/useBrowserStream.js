import { useCallback, useEffect, useRef, useState } from 'react'

/**
 * Live browser stream over a WebSocket.
 *
 * Frames arrive as CDP screencast events - pushed by Chromium when the page
 * changes, not polled - and are painted onto a canvas. Input goes back up the
 * same socket, so a keystroke costs one frame of latency rather than an HTTP
 * round-trip each.
 *
 * The hook owns the socket and the painting; the component owns the canvas and
 * the event handlers.
 */
export function useBrowserStream(taskId, { enabled = true, canvasRef } = {}) {
  const [connected, setConnected] = useState(false)
  const [error, setError] = useState(null)
  // Page CSS size the current frame was captured from. Input is mapped into
  // this space, so it has to come from the frame rather than be assumed.
  const [deviceSize, setDeviceSize] = useState(null)
  const socketRef = useRef(null)
  const pendingRef = useRef(null)
  const rafRef = useRef(0)

  /** Paint at most one frame per animation frame; drop anything older. */
  const schedulePaint = useCallback(
    (dataUrl, metadata) => {
      pendingRef.current = { dataUrl, metadata }
      if (rafRef.current) return
      rafRef.current = requestAnimationFrame(() => {
        rafRef.current = 0
        const next = pendingRef.current
        pendingRef.current = null
        const canvas = canvasRef?.current
        if (!next || !canvas) return

        const image = new Image()
        image.onload = () => {
          if (canvas.width !== image.width || canvas.height !== image.height) {
            canvas.width = image.width
            canvas.height = image.height
          }
          canvas.getContext('2d').drawImage(image, 0, 0)
        }
        image.src = next.dataUrl
      })
    },
    [canvasRef],
  )

  useEffect(() => {
    if (!taskId || !enabled) return undefined

    const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const socket = new WebSocket(
      `${scheme}://${window.location.host}/tasks/${taskId}/browser/stream`,
    )
    socketRef.current = socket
    let closed = false

    socket.onopen = () => !closed && setError(null)

    socket.onmessage = (message) => {
      let payload
      try {
        payload = JSON.parse(message.data)
      } catch {
        return
      }
      if (payload.type === 'frame') {
        if (!connected) setConnected(true)
        const meta = payload.metadata || {}
        if (meta.deviceWidth && meta.deviceHeight) {
          setDeviceSize((current) =>
            current?.width === meta.deviceWidth && current?.height === meta.deviceHeight
              ? current
              : { width: meta.deviceWidth, height: meta.deviceHeight },
          )
        }
        schedulePaint(`data:image/jpeg;base64,${payload.data}`, meta)
      } else if (payload.type === 'ready') {
        setConnected(true)
        setDeviceSize({ width: payload.viewport_width, height: payload.viewport_height })
      } else if (payload.type === 'error') {
        setError(payload.detail)
      }
    }

    socket.onerror = () => !closed && setError('lost the browser stream')
    socket.onclose = (event) => {
      if (closed) return
      setConnected(false)
      // 4404: the session is simply gone (task released it). Not an error.
      if (event.code !== 1000 && event.code !== 4404) {
        setError(event.reason || 'browser stream closed')
      }
    }

    return () => {
      closed = true
      if (rafRef.current) cancelAnimationFrame(rafRef.current)
      rafRef.current = 0
      socketRef.current = null
      setConnected(false)
      socket.close(1000, 'panel closed')
    }
    // `connected` is read but must not re-open the socket.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [taskId, enabled, schedulePaint])

  /** Send one input event to the page. Silently ignored while disconnected. */
  const send = useCallback((payload) => {
    const socket = socketRef.current
    if (!payload || !socket || socket.readyState !== WebSocket.OPEN) return false
    socket.send(JSON.stringify(payload))
    return true
  }, [])

  return { connected, error, deviceSize, send }
}
