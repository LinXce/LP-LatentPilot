import assert from 'node:assert/strict'
import test from 'node:test'
import { frameTask } from '../src/frame.ts'
import { betweenViews, inWorld } from '../src/viewport.ts'
import { wheelView, zoomView } from '../src/flow/stageView.ts'
import type { Point } from '../src/flow/types.ts'

const view = { x: -127, y: 55.333, zoom: 0.83 }
const p = { x: 413, y: 228 }
const wheel = { deltaX: 0, deltaY: -42, deltaMode: 0, shiftKey: false, ctrlKey: false }
function close(a: Point, b: Point) {
  assert.ok(Math.hypot(a.x - b.x, a.y - b.y) < 1e-9)
}

test('one visual preview per frame, including handle zero and immediate commit or cancel', () => {
  const frames = new Map<number, FrameRequestCallback>()
  let count = 0
  const clock = {
    requestAnimationFrame(f: FrameRequestCallback) {
      frames.set(count, f)
      return count++
    },
    cancelAnimationFrame(n: number) {
      frames.delete(n)
    },
  }
  const calls: number[] = []
  const task = frameTask<number>((n) => {
    calls.push(n)
    if (n === 99) task.schedule(100)
  }, clock)
  for (let i = 0; i < 100; i++) task.schedule(i)
  assert.equal(frames.size, 1)
  const first = frames.get(0)!
  frames.delete(0)
  first(5)
  assert.deepEqual(calls, [99])
  assert.equal(frames.size, 1)
  task.flush()
  task.flush()
  assert.deepEqual(calls, [99, 100])
  assert.equal(frames.size, 0)
  task.schedule(101)
  task.cancel()
  task.flush()
  assert.deepEqual(calls, [99, 100])
  assert.equal(frames.size, 0)
})

test('wheel units, horizontal pan and pointer anchors preserve all deltas', () => {
  const noRead = () => {
    throw Error('pan should not need a layout read')
  }
  const pan = wheelView(view, { ...wheel, shiftKey: true }, noRead, 600)
  assert.deepEqual(pan, { ...view, x: view.x + 42 })
  assert.deepEqual(wheelView(view, { ...wheel, deltaX: 50 }, noRead, 600), {
    ...view,
    x: view.x - 50,
    y: view.y + 42,
  })
  assert.equal(wheelView(view, { ...wheel, deltaY: 0 }, noRead, 600), view)
  for (const [mode, delta, px] of [
    [0, 32, 32],
    [1, 2, 32],
    [2, 1, 110],
  ]) {
    const next = wheelView(view, { ...wheel, deltaMode: mode, deltaY: delta }, () => p, 600)
    close(inWorld(next, p), inWorld(view, p))
    assert.equal(next.zoom, view.zoom * Math.exp(-px * 0.002))
  }
  let next = view
  for (let i = 0; i < 10; i++) next = wheelView(next, { ...wheel, deltaY: -10 }, () => p, 600)
  assert.ok(Math.abs(next.zoom - view.zoom * Math.exp(0.2)) < 1e-9)
  close(inWorld(next, p), inWorld(view, p))
})

test('pinching follows the midpoint and still permits pan at the zoom limits', () => {
  const at = { x: p.x + 45, y: p.y - 90 }
  for (const [factor, zoom] of [
    [0.001, 0.14],
    [1, view.zoom],
    [1000, 2.25],
  ]) {
    const next = zoomView(view, factor, p, at)
    assert.equal(next.zoom, zoom)
    close(inWorld(next, at), inWorld(view, p))
  }
  const min = { ...view, zoom: 0.14 }
  assert.equal(zoomView(min, 0.95, p), min)
})

test('toolbar zoom keeps its anchor fixed and ends exactly at its target', () => {
  const end = zoomView(view, 2, p)
  assert.equal(betweenViews(view, end, -0.125), view)
  assert.equal(betweenViews(view, end, 1), end)
  assert.equal(betweenViews(view, end, 2), end)
  let previous = view.zoom
  for (let i = 1; i < 20; i++) {
    const frame = betweenViews(view, end, i / 20)
    assert.ok(frame.zoom > previous && frame.zoom < end.zoom)
    close(inWorld(frame, p), inWorld(view, p))
    previous = frame.zoom
  }
})
