import assert from 'node:assert/strict'
import test from 'node:test'
import { example, newBlock, link, offline, before } from '../src/flow/graph.ts'
import { repairDraft } from '../src/run/recovery.ts'

const specs = offline.capabilities.nodes
const gpu = { key: 'runtime.low_vram', value: true, label: '', restart: true } as const

test('memory options go to the real batch provider and do not alter other optimizer settings', () => {
  const original = example()
  const batch = newBlock('batch', 0, 0, {
    'training.batch_size': 4,
    'training.gradient_accumulation_steps': 3,
  })
  const connected = {
    ...original,
    nodes: [...original.nodes, batch],
    edges: [...original.edges, link(batch.id, original.target, 'batch')],
  }
  const change = { key: 'training.batch_size', value: 2, label: '', restart: true } as const
  const { flow, focus } = repairDraft(connected, specs, change)
  assert.equal(focus, batch.id)
  assert.deepEqual(before(flow, original.target, 'batch')?.params, {
    'training.batch_size': 2,
    'training.gradient_accumulation_steps': 3,
  })
  assert.equal(batch.params['training.batch_size'], 4)
  assert.throws(() => repairDraft(connected, specs, { ...change, value: 0 }))
  assert.equal(repairDraft(original, specs, change).focus, original.target)
})

test('recommendations are opt-in changes to a copy, never the source workflow', () => {
  const initial = example()
  const { flow } = repairDraft(initial, specs, gpu)
  assert.equal(before(initial, 'train', 'runtime'), undefined)
  assert.equal(before(flow, 'train', 'runtime')!.params[gpu.key], true)
  const lr = repairDraft(flow, specs, {
    key: 'training.learning_rate',
    value: 0.00005,
    label: '',
    restart: true,
  })
  assert.equal(before(lr.flow, 'train', 'optimizer')!.params['training.learning_rate'], 0.00005)
  const host = newBlock('runtime', 0, 0, { 'runtime.auto_offload': false, 'runtime.vram_budget_gib': 12 })
  const w = {
    ...initial,
    nodes: [...initial.nodes, host],
    edges: [...initial.edges, link(host.id, 'train', 'runtime')],
  }
  const next = repairDraft(w, specs, gpu)
  assert.equal(before(next.flow, 'train', 'runtime')!.inactive!['runtime.vram_budget_gib'], 12)
  assert.equal(host.params['runtime.auto_offload'], false)
  const t = newBlock('train', 900, 0)
  assert.throws(
    () =>
      repairDraft(
        { ...w, nodes: [...w.nodes, t], edges: [...w.edges, link(host.id, t.id, 'runtime')] },
        specs,
        gpu,
      ),
    /共用/,
  )
})
test('exact restore refuses compute changes, allows an isolated cache in its attached component', () => {
  const w = example()
  const start = newBlock('state', 0, 0, { 'resume.state': '@weights/s' })
  const part = newBlock('cache', 0, 0)
  const r = newBlock('runtime', 0, 0)
  w.nodes.push(start, part, r)
  w.edges.push(
    link(start.id, 'train', 'initial', 'state'),
    link(r.id, 'train', 'runtime'),
    link(part.id, r.id, 'cache'),
  )
  assert.throws(() => repairDraft(w, specs, gpu), /完整续训/)
  const isolated = repairDraft(w, specs, {
    key: 'runtime.cache_dir',
    value: '@cache/new',
    label: '',
    restart: false,
  })
  assert.equal(isolated.focus, part.id)
  assert.equal(before(isolated.flow, r.id, 'cache')!.params['runtime.cache_dir'], '@cache/new')
  assert.throws(() =>
    repairDraft(w, specs, { key: 'runtime.cache_dir', value: 'C:/other', label: '', restart: false }),
  )
})
