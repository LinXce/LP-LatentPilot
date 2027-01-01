import { strict as assert } from 'node:assert'
import test from 'node:test'
import { example, node, newBlock, link } from '../src/flow/graph.ts'
import { batchBranch, batchCopy, batchName } from '../src/flow/batch.ts'
import { workflowDiff } from '../src/flow/workflowDiff.ts'
import { templates } from '../src/flow/templates.ts'
import type { Item } from '../src/library/state.ts'

const pick = { id: 'one', revision: 1, index: 0, title: '选用 A' }
const item: Item = {
  ...pick,
  name: 'A',
  updated: 0,
  kind: 'dataset',
  info: {},
  issues: [],
  payload: { 'data.directory': '@data_new', 'data.repeats': 12, 'data.prefix': 'cat' },
}
const key = (x: string) => x

test('batch keeps workflow controls and independent holdouts, isolates names and rejects stale entries', () => {
  const w = example()
  const host = node(w, 'subset')!
  host.params = {
    'data.directory': '@data_old',
    'data.mask_directory': '@data_old/masks',
    'data.repeats': 3,
    'data.weight': 0.3,
    'data.edits': [{ action: 'add', tag: 'old' }],
  }
  w.nodes.push(
    newBlock('subset', 0, 600, { 'data.directory': '@data_test', 'data.validation_only': true }, 'hold'),
  )
  w.edges.push(link('hold', 'dataset', 'subset'))
  const original = structuredClone(w)
  assert.deepEqual(
    batchBranch(w).slots.map((n) => n.id),
    ['subset'],
  )
  const copy = batchCopy(w, host.id, pick, item, 0, key)
  assert.deepEqual(w, original)
  const result = node(copy, 'subset')!.params
  assert.equal(result['data.directory'], '@data_new')
  assert.equal(result['data.prefix'], 'cat')
  assert.equal(result['data.weight'], 0.3)
  assert.equal(result['data.repeats'], 3)
  assert.ok(!result['data.mask_directory'] && !result['data.edits'])
  assert.deepEqual(node(copy, 'hold'), node(w, 'hold'))
  assert.equal(node(copy, 'output')!.params['output.name'], 'moss-study-01-选用 A')
  assert.throws(() => batchCopy(w, host.id, pick, { ...item, revision: 2 }, 0, key), /已更改/)
  assert.throws(() => batchCopy(w, 'hold', pick, item, 0, key), /请选择/)
  const out = newBlock('output', 0, 0, { 'output.name': 'COM2.txt' })
  const safe = batchName(out, 0, '<bad*>/尾' + '_'.repeat(140))
  assert.ok(safe.startsWith('_COM2.txt-01-') && safe.length <= 120 && !/[<>/*]/.test(safe))
})
test('slider batch uses pairs and keeps training prompt and sign', () => {
  const w = templates.find((t) => t.start?.purpose === 'Slider LoRA')!.create()
  const host = node(w, 'slider')!
  host.params['data.slider_target'] = 'stay'
  const pair = {
    ...item,
    collection: {
      paired: true,
      primary: 0,
      note: '',
      caption: 'other',
      entries: ['cold', 'warm'].map((name) => ({ name, params: { 'data.directory': '@data_x/' + name } })),
    },
  }
  assert.equal(batchBranch(w).paired, true)
  const copy = batchCopy(w, host.id, pick, pair, 0, key)
  const p = node(copy, 'slider')!.params
  assert.equal(p['data.slider_negative_dir'], '@data_x/cold')
  assert.equal(p['data.slider_positive_dir'], '@data_x/warm')
  assert.equal(p['data.slider_target'], 'stay')
  assert.throws(() => batchCopy(w, host.id, pick, item, 0, key), /已更改/)
  const text = structuredClone(w)
  node(text, 'slider')!.params['data.slider_mode'] = 'text'
  assert.equal(batchBranch(text).slots.length, 0)
})
test('version diff includes unused nodes, inactive settings and ordering within each multi-input', () => {
  const a = example()
  a.nodes.push(newBlock('subset', 0, 0, {}, 'extra'), newBlock('runtime', 0, 0, {}, 'idle'))
  a.edges.push(link('extra', 'dataset', 'subset'))
  const b = structuredClone(a)
  b.revision += 1
  b.view = { x: 11, y: 0, zoom: 2 }
  b.edges.reverse()
  node(b, 'idle')!.inactive = { 'training.max_steps': 8 }
  const changes = workflowDiff(a, b)
  assert.deepEqual(changes.map((c) => c.key).sort(), ['inactive', 'subset'])
  b.edges.reverse()
  const c = structuredClone(b)
  node(c, 'idle')!.inactive = { 'training.max_steps': 8, 'training.max_epochs': 4 }
  node(b, 'idle')!.inactive = { 'training.max_epochs': 4, 'training.max_steps': 8 }
  assert.deepEqual(workflowDiff(c, b), [])
})
