import assert from 'node:assert/strict'
import test from 'node:test'
import { limitPhoto, zoomPhoto } from '../src/library/photoView.ts'
import { inWorld } from '../src/viewport.ts'

const bounds = { width: 800, height: 600 }
const fit = { x: 0, y: 0, zoom: 1 }
const center = { x: 0, y: 0 }

test('portrait and panoramic photos stop at the edges and stay centered along the unfilled axis', () => {
  const pan = { x: 900, y: -1150, zoom: 2 }
  assert.deepEqual(limitPhoto(pan, 0.25, bounds), { x: 0, y: -300, zoom: 2 })
  assert.deepEqual(limitPhoto(pan, 4, bounds), { x: 400, y: 0, zoom: 2 })
  assert.deepEqual(limitPhoto(pan, 1, bounds), { x: 200, y: -300, zoom: 2 })
  assert.deepEqual(limitPhoto(pan, 1, { width: 1200, height: 400 }), { x: 0, y: -200, zoom: 2 })
  assert.equal(limitPhoto(fit, 0.3, bounds), fit)
})

test('zoom stays anchored while the pinch midpoint moves, resets to fit and clamps to 8×', () => {
  const a = { x: 43, y: -27 },
    b = { x: 75, y: 13 }
  const initial = zoomPhoto(fit, 2, 1, bounds, a)
  const next = zoomPhoto(initial, 10, 1, bounds, a, b)
  assert.equal(next.zoom, 8)
  assert.deepEqual(inWorld(next, b), inWorld(initial, a))
  assert.deepEqual(zoomPhoto(next, 0.05, 1, bounds, center), fit)
  assert.equal(zoomPhoto(next, 2, 1, bounds, center), next)
})
