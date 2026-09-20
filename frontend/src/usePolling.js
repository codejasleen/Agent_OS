import { useEffect, useRef } from 'react'

/**
 * Poll a callback on an interval, pausing while the tab is hidden.
 *
 * A background tab does not need fresh data, and polling it anyway floods the
 * server log and wastes connections. On becoming visible again we refresh
 * immediately rather than waiting out the remaining interval, so the UI is
 * never stale at the moment someone looks at it.
 *
 * This is for periodic snapshots only. Live task progress comes from the SSE
 * stream, which is deliberately left alone.
 */
export function usePolling(callback, intervalMs, { enabled = true } = {}) {
  const saved = useRef(callback)
  saved.current = callback

  useEffect(() => {
    if (!enabled) return undefined

    let timer = null
    const run = () => saved.current?.()

    const start = () => {
      if (timer !== null) return
      timer = setInterval(() => {
        if (!document.hidden) run()
      }, intervalMs)
    }

    const stop = () => {
      if (timer === null) return
      clearInterval(timer)
      timer = null
    }

    const onVisibility = () => {
      if (document.hidden) {
        stop()
      } else {
        run() // catch up straight away
        start()
      }
    }

    run()
    if (!document.hidden) start()
    document.addEventListener('visibilitychange', onVisibility)

    return () => {
      stop()
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [intervalMs, enabled])
}

/** Shared cadences, in milliseconds. */
export const POLL = {
  health: 60_000,
  tasks: 30_000,
  documents: 20_000,
  //: Slow heartbeat for the URL/title/keep-open chrome only. Frames do not
  //: poll - they are pushed over the browser stream socket.
  browserStatus: 5_000,
}
