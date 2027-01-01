import assert from 'node:assert/strict'
import test from 'node:test'
import { connect, example, link, newBlock, offline, readWorkflow } from '../src/flow/graph.ts'
import { valueInputs } from '../src/flow/valuePorts.ts'
import type { Pin } from '../src/flow/types.ts'

const specs = offline.capabilities.nodes
const origin: Pin = { node: 'source', side: 'out', id: 'value' }

test('unused inputs disappear, while a restored connection stays visible until its last source leaves', () => {
  const w = example()
  w.nodes.push(
    newBlock('value', 0, 0, { 'training.max_steps': 20 }, 'source'),
    newBlock('value', 0, 0, { 'training.batch_size': 2 }, 'batch'),
  )
  assert.equal(valueInputs(w, specs).size, 0)
  assert.equal(valueInputs(w, specs, { node: 'train', id: 'output', side: 'out' }).size, 0)
  assert.equal(valueInputs(w, specs, { node: 'train', id: 'value', side: 'in' }).size, 0)
  assert.deepEqual([...valueInputs(w, specs, origin)], [['train', { connected: false, suggested: true }]])
  const edges = [...w.edges, link('batch', 'train', 'value')]
  const loaded = readWorkflow(JSON.stringify({ ...w, edges }))
  assert.deepEqual(valueInputs(loaded, specs, origin).get('train'), { connected: true, suggested: true })
  const both = { ...loaded, edges: [...edges, link('source', 'train', 'value')] }
  assert.deepEqual(valueInputs(both, specs, origin).get('train'), { connected: true, suggested: false })
  assert.equal(valueInputs({ ...both, edges }, specs).size, 1)
  assert.equal(valueInputs({ ...both, edges: w.edges }, specs).size, 0)
})

test('shared input previews agree with the actual connection rules, including modules and alternate units', () => {
  const w = example()
  w.nodes.push(
    newBlock('batch', 0, 0, {}, 'batch'),
    newBlock('value', 0, 0, { 'data.megapixels': 1 }, 'mp'),
    newBlock('value', 0, 0, { 'training.max_epochs': 5 }, 'epochs'),
    newBlock('checkpoint', 0, 0, {}, 'checkpoint'),
    newBlock('train', 0, 0, {}, 'second'),
  )
  w.edges.push(
    link('batch', 'train', 'batch'),
    link('mp', 'dataset', 'value'),
    link('epochs', 'train', 'value'),
  )
  for (const [key, expected] of [
    ['training.batch_size', ['batch', 'second']],
    ['training.max_steps', ['second']],
    ['training.checkpoint_every', ['checkpoint']],
    ['data.resolution', []],
    ['model.root', []],
  ] as const) {
    const graph = { ...w, nodes: [...w.nodes, newBlock('value', 0, 0, { [key]: 1 }, origin.node)] }
    const ports = valueInputs(graph, specs, origin)
    assert.deepEqual(
      [...ports].filter(([, port]) => port.suggested).map(([id]) => id),
      expected,
      key,
    )
    for (const n of w.nodes) {
      const wire = () => connect(graph, origin, { node: n.id, side: 'in', id: 'value' }, specs)
      if (ports.get(n.id)?.suggested) assert.doesNotThrow(wire)
      else assert.throws(wire)
    }
  }
})
