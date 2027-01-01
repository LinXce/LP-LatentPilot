import assert from 'node:assert/strict'
import test from 'node:test'
import { shallowRef } from 'vue'
import { example, offline } from '../src/flow/graph.ts'
import { useStageProjection } from '../src/flow/useStageProjection.ts'
import type { Block, Pin, Point } from '../src/flow/types.ts'

function project() {
  const draft = example()
  const state = {
    doc: shallowRef(draft),
    specs: shallowRef(offline.capabilities.nodes),
    view: shallowRef({ x: 0, y: 0, zoom: 1 }),
    size: shallowRef({ w: 1600, h: 900 }),
    readonly: shallowRef(false),
    displayed: shallowRef(draft.nodes),
    byId: shallowRef(new Map(draft.nodes.map((n) => [n.id, n]))),
    staging: shallowRef(new Map<string, Block>()),
    pin: shallowRef<Pin>(),
    pointer: shallowRef<Point>(),
  }
  return { ...state, ...useStageProjection(state) }
}

test('panning and moving one card reuse unrelated wire geometry without moving the draft', () => {
  const p = project()
  const draft = JSON.stringify(p.doc.value)
  const staticLines = p.wires.value
  assert.equal(staticLines.length, 5)
  const ref = staticLines.find((x) => x.source === 'dataset')!
  p.view.value = { x: -5000, y: 0, zoom: 1.2 }
  assert.equal(p.wires.value.length, 0)
  assert.equal(p.visible.value.length, 0)
  p.view.value = { x: 0, y: 0, zoom: 0.65 }
  assert.equal(p.wires.value[0], staticLines[0])
  const moved = p.byId.value.get('dataset')!
  p.staging.value = new Map([['dataset', { ...moved, y: moved.y + 92 }]])
  const updated = p.wires.value.find((x) => x.source === 'dataset')!
  assert.equal(updated.a.y, ref.a.y + 92)
  assert.deepEqual(updated.b, ref.b)
  assert.equal(p.wires.value[0], staticLines[0])
  const keys = p.moving.value
  p.staging.value = new Map([['dataset', { ...moved, x: moved.x + 51 }]])
  assert.equal(p.moving.value, keys)
  p.staging.value = new Map()
  assert.equal(
    p.wires.value.find((x) => x.source === 'dataset'),
    ref,
  )
  assert.equal(JSON.stringify(p.doc.value), draft)
})
test('a temporary wire follows a pointer without refreshing the shared sockets', () => {
  const p = project()
  const sources = p.sharedInputs.value
  const lines = p.wires.value
  p.pin.value = { node: 'dataset', id: 'data', side: 'out' }
  assert.equal(p.trace.value, '')
  p.pointer.value = { x: 500, y: 130 }
  assert.ok(p.trace.value.endsWith('500,130'))
  assert.equal(p.wires.value, lines)
  assert.equal(p.sharedInputs.value, sources)
  p.pin.value = undefined
  assert.equal(p.trace.value, '')
})
