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

test('the visible sets stay stable between boundaries but track replacements and reordering', () => {
  const p = project()
  const cards = p.visible.value
  const wires = p.wires.value
  p.view.value = { x: 0.5, y: -1, zoom: 1.001 }
  assert.equal(p.visible.value, cards)
  assert.equal(p.wires.value, wires)
  p.size.value = { w: 1590, h: 899 }
  assert.equal(p.visible.value, cards)
  assert.equal(p.wires.value, wires)
  const replacement = { ...cards[0], x: cards[0].x + 2 }
  p.staging.value = new Map([[replacement.id, replacement]])
  assert.notEqual(p.visible.value, cards)
  assert.equal(p.visible.value[0], replacement)
  p.staging.value = new Map()
  p.displayed.value = [...p.displayed.value].reverse()
  assert.deepEqual(p.visible.value, [...cards].reverse())
  p.view.value = { x: -380, y: 0, zoom: 1 }
  const fewer = p.visible.value
  assert.ok(fewer.length > 0 && fewer.length < cards.length)
  p.view.value = { x: -380.01, y: 0, zoom: 1 }
  assert.equal(p.visible.value, fewer)
  p.view.value = { x: 0, y: 0, zoom: 1 }
  assert.deepEqual(p.visible.value, [...cards].reverse())
})

test('a compact bundle is rendered only once and cannot leave its members in the raster', () => {
  const p = project()
  const pair = p.displayed.value.slice(0, 2)
  const grouped = p.displayed.value.map((n) =>
    pair.includes(n)
      ? {
          ...n,
          group: 'pair',
          bundle: { name: 'Pair', compact: true, fields: [] },
        }
      : n,
  )
  p.displayed.value = grouped
  assert.equal(p.visibleBundles.value.length, 1)
  const layer = p.rasterItems.value
  assert.deepEqual(layer, grouped.slice(2))
  assert.deepEqual(p.visible.value, layer)
  p.view.value = { x: -50, y: 1, zoom: 0.22 }
  p.staging.value = new Map(pair.map((n) => [n.id, { ...n, x: n.x + 10 }]))
  assert.equal(p.rasterItems.value, layer)
  p.readonly.value = true
  assert.deepEqual(p.rasterItems.value, grouped)
  assert.equal(p.visibleBundles.value.length, 0)
})

test('overview does not remount cards on every small change around a rendering threshold', () => {
  const p = project()
  const blocks = Array.from({ length: 200 }, (_, i) => ({
    ...p.doc.value.nodes[0],
    id: 'n' + i,
    x: i < 90 ? 0 : 20000,
  }))
  p.doc.value = { ...p.doc.value, nodes: blocks, edges: [] }
  p.displayed.value = blocks
  p.view.value = { x: 0, y: 0, zoom: 0.28 }
  assert.equal(p.dense.value, true)
  p.view.value = { x: 0, y: 0, zoom: 0.291 }
  assert.equal(p.dense.value, true)
  p.displayed.value = blocks.slice(0, 85)
  assert.equal(p.dense.value, true)
  p.displayed.value = blocks.slice(0, 79)
  assert.equal(p.dense.value, false)
  p.displayed.value = blocks
  assert.equal(p.dense.value, false)
  p.view.value = { x: 0, y: 0, zoom: 0.28 }
  assert.equal(p.dense.value, true)
  p.view.value = { x: 0, y: 0, zoom: 0.3 }
  assert.equal(p.dense.value, false)
})
