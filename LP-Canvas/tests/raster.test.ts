import assert from 'node:assert/strict'
import test from 'node:test'
import { rasterWindow } from '../src/flow/raster.ts'

test('raster reuses nearby views, never a stale scale after zoom, resize or large movement', () => {
  const size = { w: 900, h: 502 }
  const view = { x: 30, y: -60, zoom: 0.16 }
  const start = rasterWindow(view, size, false)
  assert.equal(rasterWindow({ ...view, x: 110 }, size, false, start), start)
  assert.notEqual(rasterWindow({ ...view, x: -200 }, size, false, start), start)
  const next = { ...view, zoom: 0.17 }
  assert.equal(rasterWindow(next, size, true, start), start)
  assert.equal(rasterWindow(next, size, false, start).z, next.zoom)
  assert.notEqual(rasterWindow({ ...view, zoom: 0.24 }, size, true, start), start)
  assert.notEqual(rasterWindow(view, { ...size, w: 920 }, true, start), start)
})

test('dense pan and zoom cannot expose an undrawn strip of the cached bitmap', () => {
  for (const size of [
    { w: 450, h: 320 },
    { w: 900, h: 507 },
    { w: 3134, h: 1754 },
  ]) {
    let previous = rasterWindow({ x: 0, y: 0, zoom: 0.16 }, size, false)
    let hits = 0
    for (let i = 0; i < 1600; i++) {
      const v = {
        x: Math.sin(i / 17) * 500,
        y: Math.cos(i / 7) * 380,
        zoom: 0.205 + 0.065 * Math.sin(i / 26),
      }
      const current = rasterWindow(v, size, true, previous)
      if (current === previous) hits++
      for (const dx of [0, size.w])
        for (const dy of [0, size.h]) {
          const x = ((dx - v.x) / v.zoom) * current.z + current.x
          const y = ((dy - v.y) / v.zoom) * current.z + current.y
          assert.ok(x >= 4 && x <= current.w - 4 && y >= 4 && y <= current.h - 4)
        }
      previous = current
    }
    assert.ok(hits > 800)
  }
})
