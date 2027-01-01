import assert from 'node:assert/strict'
import test from 'node:test'
import { exchange } from '../src/flow/documents.ts'
import { link, newBlock, node, offline, readWorkflow } from '../src/flow/graph.ts'
import { effective, expandParts, exposeKernels } from '../src/flow/modules.ts'
import { fieldOwner } from '../src/flow/preparation.ts'
import { trainingTemplate } from '../src/flow/trainingTemplates.ts'
import { applyTrial, tuningContext, type Trial } from '../src/flow/tuning.ts'
import type { Workflow } from '../src/flow/types.ts'

const create = () => trainingTemplate('moss_image_base').create()
const rt = (w: Workflow) => node(w, 'runtime')!
const specs = offline.capabilities.nodes
const trial: Trial = { id: 'prefetch', it_per_sec: 2, changes: { prefetch_batches: 2 } }

test('timing follows the target and never mutates the other consumer of a shared runtime', () => {
  const w = create()
  w.nodes.push(newBlock('train', 0, 0, {}, 'second'))
  w.edges.push(link('runtime', 'second', 'runtime'))
  const original = structuredClone(w)
  assert.equal(tuningContext(w, rt(w), offline).target?.id, 'train')
  assert.match(tuningContext({ ...w, target: '' }, rt(w), offline).reason, /选中/)
  const applied = applyTrial(w, rt(w), 'train', offline, trial)
  assert.deepEqual(w, original)
  assert.equal(applied.isolated, true)
  const next = readWorkflow(JSON.stringify({ ...w, nodes: applied.nodes, edges: applied.edges }))
  assert.deepEqual(rt(next).params, rt(w).params)
  assert.equal(effective(next, node(next, applied.runtime)!)['runtime.prefetch_batches'], 2)
  assert.ok(next.edges.some((e) => e.source === 'runtime' && e.target === 'second'))
  assert.ok(next.edges.some((e) => e.source === applied.runtime && e.target === 'train'))
})

test('timed kernel preference is written to its split owner and stays isolated after reload', () => {
  let w = create()
  Object.assign(rt(w).params, { 'runtime.compute_mode': 'fast_int8', 'runtime.nvfp4_backward': false })
  w = { ...w, ...exposeKernels(w, rt(w), specs) }
  w = {
    ...w,
    ...expandParts(
      w,
      w.nodes.find((n) => n.kind === 'kernels')!,
      specs,
    ),
  }
  w.nodes.push(newBlock('train', 0, 0, {}, 'second'))
  w.edges.push(link('runtime', 'second', 'runtime'))
  assert.equal(tuningContext(w, rt(w), offline).fourBit, true)
  const key = 'runtime.nvfp4_backward'
  const owner = fieldOwner(w, rt(w), key, specs)
  assert.notEqual(owner.id, 'runtime')
  const { nodes, edges, runtime, isolated } = applyTrial(w, rt(w), 'train', offline, {
    id: 'nvfp4',
    changes: { nvfp4_backward: true },
    it_per_sec: 1,
  })
  assert.equal(isolated, true)
  const next = readWorkflow(JSON.stringify({ ...w, nodes, edges }))
  const host = node(next, runtime)!
  assert.equal(effective(next, host)[key], true)
  // Split nodes retain the old local value in case the input is disconnected.
  assert.equal(host.params[key], rt(w).params[key])
  assert.deepEqual(
    exchange(next, 'test')
      .nodes.filter((n) => n.params[key] === true)
      .map((n) => n.id),
    [fieldOwner(next, host, key, specs).id],
  )
  assert.notEqual(fieldOwner(next, host, key, specs).id, owner.id)
  assert.equal(effective(next, rt(next))[key], false)
  assert.equal(tuningContext(next, host, offline).fourBit, false)
})

test('unmeasured patches, disconnected targets and linked values cannot be overwritten', () => {
  let w = create()
  const change = (row: Trial) => applyTrial(w, rt(w), 'train', offline, row)
  const invalid: Partial<Trial>[] = [
    { error: 'OOM' },
    { inactive: 'fallback' },
    { it_per_sec: 0 },
    { changes: {} },
    { changes: { precision: 'bf16' } },
  ]
  for (const bad of invalid) {
    assert.throws(() => change({ ...trial, ...bad }))
  }
  const value = newBlock('value', 0, 0, { 'runtime.prefetch_batches': 0 })
  w = { ...w, nodes: [...w.nodes, value], edges: [...w.edges, link(value.id, 'runtime', 'value')] }
  assert.throws(() => change(trial), /共享值/)
  w = { ...w, edges: w.edges.filter((e) => e.source !== 'runtime') }
  assert.match(tuningContext(w, rt(w), offline).reason, /接入/)
  assert.throws(() => change(trial), /分支/)
})
