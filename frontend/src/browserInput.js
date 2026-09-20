/**
 * Translating DOM events on the rendered frame into page-space input events.
 *
 * Kept pure and separate from the component so the arithmetic that decides
 * *where* a click lands can be tested directly. Getting this wrong is silent:
 * the click still happens, just on the wrong element.
 *
 * The frame is an <img> under `object-fit: contain`, so it is scaled down and
 * letterboxed inside its box. The screenshot is captured at the browser
 * context's viewport size with no device scale factor, which means the image's
 * natural pixels *are* viewport CSS pixels - once the scale and the letterbox
 * offset are undone, the result is directly usable as page coordinates.
 */

/** Modifier keys, in the order Playwright expects them composed. */
const MODIFIER_ORDER = ['Control', 'Alt', 'Shift', 'Meta']

/**
 * Where an <img> with `object-fit: contain` actually paints inside its box.
 * Returns the scale factor and the letterbox offsets.
 */
export function containedRect(boxWidth, boxHeight, naturalWidth, naturalHeight) {
  if (!naturalWidth || !naturalHeight || !boxWidth || !boxHeight) {
    return { scale: 1, offsetX: 0, offsetY: 0, width: 0, height: 0 }
  }
  const scale = Math.min(boxWidth / naturalWidth, boxHeight / naturalHeight)
  const width = naturalWidth * scale
  const height = naturalHeight * scale
  return {
    scale,
    width,
    height,
    offsetX: (boxWidth - width) / 2,
    offsetY: (boxHeight - height) / 2,
  }
}

/**
 * Map a viewport-space pointer position onto page coordinates.
 *
 * `rect` is the image's bounding box; `natural` is its intrinsic size. Returns
 * null when the point falls on the letterbox margin rather than the page, so
 * the caller can ignore it instead of clamping a miss onto the edge.
 */
export function mapPointToPage(clientX, clientY, rect, natural) {
  const { scale, offsetX, offsetY, width, height } = containedRect(
    rect.width, rect.height, natural.width, natural.height,
  )
  if (!scale || !width || !height) return null

  const x = (clientX - rect.left - offsetX) / scale
  const y = (clientY - rect.top - offsetY) / scale

  if (x < 0 || y < 0 || x > natural.width || y > natural.height) return null
  return { x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100 }
}

/**
 * Rescale a point from frame pixels into page CSS pixels.
 *
 * Frames are requested at the viewport's own size, so usually this is a no-op.
 * Chromium may still downscale a large viewport to satisfy `maxWidth`, and each
 * screencast frame reports the page size it was captured from - so trust that
 * rather than assuming 1:1.
 */
export function frameToPage(point, frameSize, deviceSize) {
  if (!point) return null
  if (!deviceSize?.width || !deviceSize?.height || !frameSize?.width || !frameSize?.height) {
    return point
  }
  return {
    x: Math.round((point.x * deviceSize.width) / frameSize.width * 100) / 100,
    y: Math.round((point.y * deviceSize.height) / frameSize.height * 100) / 100,
  }
}

/** Modifiers held during a DOM event, normalised to Playwright's names. */
export function modifiersOf(event) {
  const held = {
    Control: event.ctrlKey,
    Alt: event.altKey,
    Shift: event.shiftKey,
    Meta: event.metaKey,
  }
  return MODIFIER_ORDER.filter((name) => held[name])
}

/**
 * Turn a keydown into an input payload.
 *
 * Printable characters with no command modifier are sent as `type`, which
 * produces the same input events a real keystroke would. Everything else -
 * Enter, Tab, arrows, Ctrl+A - is sent as `key`, because those have to reach
 * the page as key presses rather than as text.
 *
 * Returns null for a bare modifier keydown, which carries no input of its own.
 */
export function keyEventToPayload(event) {
  const key = event.key
  if (!key || ['Control', 'Alt', 'Shift', 'Meta'].includes(key)) return null

  const modifiers = modifiersOf(event)
  const commandModifier = modifiers.some((m) => m !== 'Shift')

  if (key.length === 1 && !commandModifier) {
    return { type: 'type', text: key }
  }
  return { type: 'key', key, modifiers }
}

/**
 * Turn a wheel event into a page-space scroll at a point.
 *
 * `deltaMode` 1 is lines and 2 is pages; normalise both to pixels so a
 * trackpad and a mouse wheel scroll by comparable amounts.
 */
export function wheelToPayload(event, point, viewportHeight = 800) {
  const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewportHeight : 1
  return {
    type: 'wheel',
    x: point.x,
    y: point.y,
    delta_x: Math.round(event.deltaX * unit),
    delta_y: Math.round(event.deltaY * unit),
  }
}

/** Turn a mouse event into a click or double-click payload. */
export function clickToPayload(event, point, { double = false } = {}) {
  return {
    type: double ? 'dblclick' : 'click',
    x: point.x,
    y: point.y,
    button: event.button === 2 ? 'right' : event.button === 1 ? 'middle' : 'left',
  }
}
