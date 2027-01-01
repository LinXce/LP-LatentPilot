import test from 'node:test'
import assert from 'node:assert/strict'
import { example, readWorkflow, upstream, connect, selection, offline, edgeKey } from '../src/flow/graph.ts'
import type { Pin } from '../src/flow/types.ts'
import { bounds, fit } from '../src/flow/visual.ts'
const specs = offline.capabilities.nodes
test('template has one executable six-node branch', () => {
  const w = example()
  assert.equal(upstream(w).size, 6)
  assert.equal(w.edges.length, 5)
  assert.deepEqual(selection(w), ['moss_image_base', 'lora'])
  assert.deepEqual(readWorkflow(JSON.stringify(w)), w)
  assert.equal(Object.keys(specs).length, 14)
})
test('catalog and native selection cover the four supported pairs', () => {
  for (const pair of offline.capabilities.components.compatibility) {
    const catalog = offline.catalogs[pair.base_model + '/' + pair.adapter]
    assert.equal(Object.keys(catalog.fields).length, pair.adapter === 'lora' ? 94 : 95)
    assert.equal(catalog.fields['components.adapter'].default, pair.adapter)
    for (const f of Object.values(catalog.fields))
      assert.ok(f.owner === 'protocol' || Object.hasOwn(specs, f.owner))
  }
})
test('rewiring a single input replaces just its link and respects direction', () => {
  const w = example(),
    src = { node: 'model', id: 'base', side: 'out' } as Pin,
    dst = { node: 'adapter', id: 'base', side: 'in' } as Pin
  assert.throws(() => connect(w, src, dst, specs))
  assert.throws(() => connect(w, src, { ...dst, node: 'train', id: 'adapted' }, specs))
  w.nodes.push({ ...w.nodes[0], id: 'other' })
  const edges = connect(w, dst, { ...src, node: 'other' }, specs)
  assert.equal(edges.length, 5)
  assert.equal(new Set(edges.map(edgeKey)).size, 5)
  assert.ok(!upstream({ ...w, edges }).has('model'))
})
test('invalid and unknown workflows are handled without altering valid input', () => {
  const w = example()
  const read = () => readWorkflow(JSON.stringify(w))
  w.nodes[0].kind = 'future'
  assert.equal(read().nodes[0].kind, 'future')
  w.nodes.push(w.nodes[0])
  assert.throws(read)
  w.nodes.pop()
  w.edges[0].source = 'missing'
  assert.throws(read)
  w.edges = []
  w.format = 9
  assert.throws(read)
})
test('fit contains all cards and two endpoint margins', () => {
  const nodes = example().nodes,
    b = bounds(nodes)
  for (const width of [350, 860, 1320]) {
    const v = fit(nodes, width, 760)
    assert.ok(v.x >= 20 && v.x + b.w * v.zoom <= width - 20)
    assert.ok(v.y >= 25 && v.y + b.h * v.zoom <= 740)
  }
})

test('corrupted list drafts, duplicate links and invalid zoom never reach components', () => {
  const w = example()
  const read = () => readWorkflow(JSON.stringify(w))
  w.view = { x: 0, y: 0, zoom: 0 }
  assert.equal(read().view, undefined)
  w.view = { x: 0, y: 0, zoom: Number.MIN_VALUE }
  assert.equal(read().view, undefined)
  w.view = { x: 1e300, y: 0, zoom: 1 }
  assert.equal(read().view, undefined)
  w.view = { x: 0, y: 0, zoom: 0.14 }
  assert.deepEqual(read().view, w.view)
  w.nodes[0].params['model.search_dirs'] = 'bad'
  assert.throws(read)
  delete w.nodes[0].params['model.search_dirs']
  w.nodes[0].drafts = { moss_image_base: { 'model.search_dirs': 'bad' } }
  assert.throws(read)
  delete w.nodes[0].drafts
  w.nodes[0].inactive = { 'model.root': [123] }
  assert.throws(read)
  delete w.nodes[0].inactive
  w.nodes[1].drafts = { lokr: { 'lokr.blocks': ['bad'] } }
  assert.throws(read)
  delete w.nodes[1].drafts
  w.nodes[1].params['lora.rank'] = 4
  assert.deepEqual(read().nodes[1], w.nodes[1])
  w.edges.push(w.edges[0])
  assert.throws(read)
})
