import assert from 'node:assert/strict'
import test from 'node:test'
import { edgeKey, example, link, newBlock, node, offline } from '../src/flow/graph.ts'
import { duplicateFragment, planAddition, removal, selectedFragment } from '../src/flow/graphEdits.ts'
import { graphLimits } from '../src/flow/workflowSize.ts'

const drop = { x: 1500.4, y: 250.6 }
const { capabilities } = offline

test('adding a sampler commits its prompt card and links together, respecting older services', () => {
  const w = example()
  const before = structuredClone(w)
  const pin = { node: w.target, side: 'out', id: 'sample' } as const
  const change = planAddition(w, 'sample', drop, capabilities, pin)
  assert.ok(change?.flow)
  const { flow, block } = change
  const prompts = flow.nodes.at(-1)!
  assert.equal(block.x, 1500)
  assert.equal(block.y, 251)
  assert.equal(prompts.kind, 'prompts')
  assert.deepEqual(flow.edges.slice(-2), [
    link(w.target, block.id, 'sample'),
    link(prompts.id, block.id, 'prompts'),
  ])
  const local = planAddition(w, 'sample', drop, { ...capabilities, features: [] })
  assert.equal(local?.flow?.nodes.length, w.nodes.length + 1)
  const fromPrompt = planAddition(flow, 'sample', drop, capabilities, {
    node: prompts.id,
    side: 'out',
    id: 'prompts',
  })
  assert.equal(fromPrompt?.flow?.nodes.length, flow.nodes.length + 1)
  assert.equal(fromPrompt?.flow?.edges.at(-1)?.source, prompts.id)
  assert.equal(planAddition(w, 'missing', drop, capabilities), undefined)
  assert.equal(planAddition(w, 'model', drop, capabilities, pin)?.error, '未找到对应端口')
  assert.deepEqual(w, before)
})

test('new nodes keep their initial values and avoid visible bundled cards', () => {
  const w = example()
  const visible = [newBlock('output', 1500, 251)]
  const value = planAddition(w, 'value', drop, capabilities, undefined, visible)
  const checkpoint = planAddition(w, 'checkpoint', drop, capabilities)
  assert.ok(value?.block)
  assert.notDeepEqual([value.block.x, value.block.y], [1500, 251])
  assert.deepEqual(value.block.params, { 'training.batch_size': 1 })
  assert.deepEqual(checkpoint?.block?.params, {
    'training.checkpoint_every': 0,
    'training.checkpoint_every_epochs': 1,
  })
})

test('a dropped module inherits only its fields and preserves the previous source and parked choices', () => {
  const w = example()
  const first = newBlock('batch', 0, 0, { 'training.batch_size': 4, 'training.max_steps': 12 })
  first.inactive = { 'training.max_batch_tokens': 256 }
  first.drafts = { old: { 'training.batch_size': 2 }, blank: {} }
  w.nodes.push(first)
  w.edges.push(link(first.id, w.target, 'batch'))
  const before = structuredClone(w)
  const pin = { node: w.target, side: 'in', id: 'batch' } as const
  const change = planAddition(w, 'batch', drop, capabilities, pin)
  assert.ok(change?.copied)
  assert.deepEqual(change.block.params, { 'training.batch_size': 4 })
  assert.deepEqual(change.block.inactive, first.inactive)
  assert.deepEqual(change.block.drafts, first.drafts)
  assert.equal(change.flow.edges.length, w.edges.length)
  assert.equal(change.flow.edges.at(-1)?.source, change.block.id)
  const malformed = { ...w, edges: [...w.edges, link(first.id, w.target, 'batch')] }
  assert.equal(planAddition(malformed, 'batch', drop, capabilities, pin)?.error, '请先检查该组件的现有连线')
  assert.deepEqual(w, before)
})

test('a stale wire selection cannot delete nodes, while node deletion drops all incident wires', () => {
  const w = example()
  const edge = edgeKey(w.edges.at(-1)!)
  const change = removal(w, [w.target], edge)!
  assert.deepEqual(change, { edges: w.edges.slice(0, -1) })
  assert.equal(removal({ ...w, ...change }, [w.target], edge), undefined)
  assert.equal(removal(w, [], ''), undefined)
  const removed = removal(w, [w.target], '')
  assert.equal(removed?.nodes?.length, w.nodes.length - 1)
  assert.deepEqual(removed?.edges, [link('model', 'adapter', 'base'), link('subset', 'dataset', 'subset')])
})

test('pasting remaps groups, ordered subset references and internal links while leaving the source intact', () => {
  const w = example()
  const dataset = node(w, 'dataset')!
  dataset.subset_keys = { subset: ['weight'], other: ['path'] }
  dataset.group = node(w, 'subset')!.group = 'group'
  const before = structuredClone(w)
  const fragment = selectedFragment(w, ['dataset', 'subset'])
  assert.deepEqual(fragment.edges, [link('subset', 'dataset', 'subset')])
  const pasted = duplicateFragment(w, fragment, { x: 12, y: -2 })!
  const [a, b] = pasted.nodes.slice(-2)
  assert.deepEqual(pasted.selected, [a.id, b.id])
  assert.equal(b.x, dataset.x + 12)
  assert.equal(b.y, dataset.y - 2)
  assert.ok(a.group && a.group !== 'group')
  assert.equal(a.group, b.group)
  assert.deepEqual(b.subset_keys, { [a.id]: ['weight'], other: ['path'] })
  assert.deepEqual(pasted.edges.at(-1), link(a.id, b.id, 'subset'))
  const full = { ...w, edges: Array(graphLimits.edges).fill(w.edges[0]) }
  assert.equal(duplicateFragment(full, fragment, drop), undefined)
  assert.deepEqual(w, before)
})
