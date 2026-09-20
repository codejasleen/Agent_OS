/**
 * Coordinate mapping and event translation for the shared browser surface.
 *
 * Run with `npm test` (Node's built-in runner - no test dependency).
 *
 * These matter because getting them wrong fails silently: the click still
 * reaches Chromium, it just lands on the wrong element.
 */

import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  clickToPayload,
  containedRect,
  frameToPage,
  keyEventToPayload,
  mapPointToPage,
  modifiersOf,
  wheelToPayload,
} from './browserInput.js'

/** A 1280x800 screenshot rendered into a box, as the panel does it. */
const natural = { width: 1280, height: 800 }
const rectAt = (left, top, width, height) => ({ left, top, width, height })

describe('containedRect', () => {
  it('scales down to fit and centres the letterbox', () => {
    // A 1280x800 image (1.6) in a 640x800 box (0.8): width binds.
    const fit = containedRect(640, 800, 1280, 800)
    assert.equal(fit.scale, 0.5)
    assert.equal(fit.width, 640)
    assert.equal(fit.height, 400)
    assert.equal(fit.offsetX, 0)
    assert.equal(fit.offsetY, 200) // centred vertically
  })

  it('letterboxes horizontally when height binds', () => {
    const fit = containedRect(1280, 400, 1280, 800)
    assert.equal(fit.scale, 0.5)
    assert.equal(fit.offsetX, 320)
    assert.equal(fit.offsetY, 0)
  })

  it('survives a zero-sized image without dividing by zero', () => {
    assert.equal(containedRect(100, 100, 0, 0).scale, 1)
  })
})

describe('mapPointToPage', () => {
  it('maps 1:1 when the image is rendered at natural size', () => {
    const point = mapPointToPage(300, 200, rectAt(0, 0, 1280, 800), natural)
    assert.deepEqual(point, { x: 300, y: 200 })
  })

  it('undoes the scale when the image is shrunk', () => {
    // Half scale, no letterbox: a click at 150,100 is page 300,200.
    const point = mapPointToPage(150, 100, rectAt(0, 0, 640, 400), natural)
    assert.deepEqual(point, { x: 300, y: 200 })
  })

  it('accounts for the panel offset on the screen', () => {
    // Panel starts 400px from the left, 60px down, rendered at half scale.
    const point = mapPointToPage(400 + 150, 60 + 100, rectAt(400, 60, 640, 400), natural)
    assert.deepEqual(point, { x: 300, y: 200 })
  })

  it('accounts for the letterbox offset', () => {
    // 1280x800 into a 640x800 box: 200px of dead space top and bottom.
    const rect = rectAt(0, 0, 640, 800)
    assert.deepEqual(mapPointToPage(0, 200, rect, natural), { x: 0, y: 0 })
    assert.deepEqual(mapPointToPage(320, 400, rect, natural), { x: 640, y: 400 })
  })

  it('returns null for a click on the letterbox margin', () => {
    // y=100 is above the painted image, so it is not a click on the page.
    assert.equal(mapPointToPage(320, 100, rectAt(0, 0, 640, 800), natural), null)
    assert.equal(mapPointToPage(320, 700, rectAt(0, 0, 640, 800), natural), null)
  })

  it('maps the far corner to the far corner', () => {
    assert.deepEqual(
      mapPointToPage(640, 400, rectAt(0, 0, 640, 400), natural),
      { x: 1280, y: 800 },
    )
  })

  it('returns null before the first frame has loaded', () => {
    assert.equal(mapPointToPage(10, 10, rectAt(0, 0, 640, 400), { width: 0, height: 0 }), null)
  })
})

describe('frameToPage', () => {
  it('is a no-op when the frame matches the page size', () => {
    const point = frameToPage({ x: 300, y: 200 }, natural, { width: 1280, height: 800 })
    assert.deepEqual(point, { x: 300, y: 200 })
  })

  it('scales up when Chromium downscaled the frame', () => {
    // Chromium capped the frame at 640x400 for a 1280x800 page.
    const point = frameToPage({ x: 160, y: 100 }, { width: 640, height: 400 }, {
      width: 1280, height: 800,
    })
    assert.deepEqual(point, { x: 320, y: 200 })
  })

  it('passes the point through when metadata has not arrived yet', () => {
    assert.deepEqual(frameToPage({ x: 5, y: 6 }, natural, null), { x: 5, y: 6 })
  })

  it('propagates a missed click rather than inventing a point', () => {
    assert.equal(frameToPage(null, natural, { width: 1280, height: 800 }), null)
  })

  it('composes with mapPointToPage for a scaled, letterboxed canvas', () => {
    // Canvas holds a 640x400 frame of a 1280x800 page, rendered into a
    // 640x800 box so there is 200px of letterbox top and bottom.
    const frame = { width: 640, height: 400 }
    const inFrame = mapPointToPage(320, 400, rectAt(0, 0, 640, 800), frame)
    assert.deepEqual(inFrame, { x: 320, y: 200 })
    assert.deepEqual(frameToPage(inFrame, frame, { width: 1280, height: 800 }), {
      x: 640, y: 400,
    })
  })
})

describe('keyEventToPayload', () => {
  it('sends a printable character as text', () => {
    assert.deepEqual(keyEventToPayload({ key: 'a' }), { type: 'type', text: 'a' })
  })

  it('keeps Shift+letter as text, since Shift only makes it uppercase', () => {
    assert.deepEqual(
      keyEventToPayload({ key: 'A', shiftKey: true }),
      { type: 'type', text: 'A' },
    )
  })

  it('sends named keys as key presses', () => {
    assert.deepEqual(
      keyEventToPayload({ key: 'Enter' }),
      { type: 'key', key: 'Enter', modifiers: [] },
    )
    assert.equal(keyEventToPayload({ key: 'Tab' }).type, 'key')
    assert.equal(keyEventToPayload({ key: 'ArrowDown' }).type, 'key')
    assert.equal(keyEventToPayload({ key: 'Backspace' }).type, 'key')
  })

  it('sends a command chord as a key press, not as text', () => {
    assert.deepEqual(
      keyEventToPayload({ key: 'a', ctrlKey: true }),
      { type: 'key', key: 'a', modifiers: ['Control'] },
    )
  })

  it('orders modifiers the way Playwright composes them', () => {
    const payload = keyEventToPayload({
      key: 'ArrowLeft', ctrlKey: true, shiftKey: true, altKey: true,
    })
    assert.deepEqual(payload.modifiers, ['Control', 'Alt', 'Shift'])
  })

  it('ignores a bare modifier keydown', () => {
    for (const key of ['Control', 'Alt', 'Shift', 'Meta']) {
      assert.equal(keyEventToPayload({ key }), null)
    }
  })

  it('ignores an event with no key', () => {
    assert.equal(keyEventToPayload({}), null)
  })
})

describe('modifiersOf', () => {
  it('reports nothing when no modifier is held', () => {
    assert.deepEqual(modifiersOf({}), [])
  })

  it('reports every held modifier', () => {
    assert.deepEqual(
      modifiersOf({ ctrlKey: true, altKey: true, shiftKey: true, metaKey: true }),
      ['Control', 'Alt', 'Shift', 'Meta'],
    )
  })
})

describe('wheelToPayload', () => {
  const point = { x: 300, y: 400 }

  it('passes pixel deltas through and scrolls at the pointer', () => {
    const payload = wheelToPayload({ deltaX: 0, deltaY: 240, deltaMode: 0 }, point)
    assert.deepEqual(payload, {
      type: 'wheel', x: 300, y: 400, delta_x: 0, delta_y: 240,
    })
  })

  it('converts line-mode deltas to pixels', () => {
    const payload = wheelToPayload({ deltaX: 0, deltaY: 3, deltaMode: 1 }, point)
    assert.equal(payload.delta_y, 48)
  })

  it('converts page-mode deltas using the real viewport height', () => {
    const payload = wheelToPayload({ deltaX: 0, deltaY: 1, deltaMode: 2 }, point, 800)
    assert.equal(payload.delta_y, 800)
  })

  it('supports horizontal scrolling', () => {
    const payload = wheelToPayload({ deltaX: -120, deltaY: 0, deltaMode: 0 }, point)
    assert.equal(payload.delta_x, -120)
  })
})

describe('clickToPayload', () => {
  const point = { x: 12, y: 34 }

  it('builds a left click by default', () => {
    assert.deepEqual(clickToPayload({ button: 0 }, point), {
      type: 'click', x: 12, y: 34, button: 'left',
    })
  })

  it('builds a double click when asked', () => {
    assert.equal(clickToPayload({ button: 0 }, point, { double: true }).type, 'dblclick')
  })

  it('maps the middle and right buttons', () => {
    assert.equal(clickToPayload({ button: 1 }, point).button, 'middle')
    assert.equal(clickToPayload({ button: 2 }, point).button, 'right')
  })
})
