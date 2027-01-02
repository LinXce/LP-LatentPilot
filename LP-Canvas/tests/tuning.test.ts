import assert from 'node:assert/strict'
import test from 'node:test'
import { exchange } from '../src/flow/documents.ts'
import { link, newBlock, node, offline, readWorkflow } from '../src/flow/graph.ts'
import { effective, expandParts, exposeKernels } from '../src/flow/modules.ts'
import { fieldOwner } from '../src/flow/preparation.ts'
import { trainingTemplate } from '../src/flow/trainingTemplates.ts'
import {
  applyTrial,
  batchImpact,
  rerankBatch,
  tuningContext,
  type Trial,
  type Tuning,
} from '../src/flow/tuning.ts'
import type { Params, Workflow } from '../src/flow/types.ts'
import type { Check } from '../src/flow/checkReport.ts'
import { batchAdjustment } from '../src/flow/batchAdvice.ts'

const create = () => trainingTemplate('moss_image_base').create()
const rt = (w: Workflow) => node(w, 'runtime')!
const specs = offline.capabilities.nodes
const trial: Trial = { id: 'prefetch', it_per_sec: 2, changes: { prefetch_batches: 2 } }

test('同批量实测建议仅更改批次，拒绝失效计划、超预算和完整续训', () => {
  const flow = create()
  const task = node(flow, 'train')!
  Object.assign(task.params, { 'training.batch_size': 1, 'training.gradient_accumulation_steps': 4 })
  const row = {
    batch: 1,
    accumulation: 4,
    examples: 100,
    steps_per_epoch: 25,
    total_steps: 75,
    partial: false,
    dropped: 0,
    it_per_sec: 1,
    median_it_per_sec: 1,
    peak_reserved_mib: 3000,
  }
  const good = {
    id: 'ok',
    scope: 'train',
    state: 'ready',
    target: flow.target,
    plan: { examples: 100, batches: 100, steps_per_epoch: 25, total_steps: 75, total_epochs: 3 },
    effective: { training: { batch_size: 1, gradient_accumulation_steps: 4 } },
    batch_offer: {
      goal: 'balanced',
      current: row,
      suggested: { ...row, batch: 2, accumulation: 2, it_per_sec: 1.1 },
      measurements: 2,
      measured_at: 1234,
      covered: 100,
      worst_reserved_mib: 3300,
      budget_mib: 4400,
    },
  } satisfies Check
  const copy = structuredClone(flow)
  const next = batchAdjustment(flow, offline, good)!
  assert.deepEqual(
    next.nodes.filter((n) => n.id !== task.id),
    flow.nodes.filter((n) => n.id !== task.id),
  )
  assert.deepEqual(next.nodes.find((n) => n.id === task.id)?.params, {
    ...task.params,
    'training.batch_size': 2,
    'training.gradient_accumulation_steps': 2,
  })
  assert.deepEqual(flow, copy)
  for (const bad of [
    { state: 'failed' },
    { target: 'old' },
    { effective: { ...good.effective, resume: { state: 'previous' } } },
    { plan: { ...good.plan, total_steps: 76 } },
    { batch_offer: { ...good.batch_offer, budget_mib: 2950 } },
    ...[
      { examples: 99 },
      { partial: true },
      { batch: 3 },
      { accumulation: 1 },
      { batch: 0.5, accumulation: 8 },
    ].map((x) => ({
      batch_offer: { ...good.batch_offer, suggested: { ...good.batch_offer!.suggested, ...x } },
    })),
  ])
    assert.equal(batchAdjustment(flow, offline, { ...good, ...bad } as Check), undefined)
})

test('显存估算只缩小微批且必须与预检预算一致，无需测速值', () => {
  const flow = create()
  const task = node(flow, 'train')!
  Object.assign(task.params, { 'training.batch_size': 4, 'training.gradient_accumulation_steps': 1 })
  const row = { examples: 32, steps_per_epoch: 8, total_steps: 80, partial: false, dropped: 0 }
  const fit = {
    goal: 'fit' as const,
    available_bytes: 8400,
    current: { ...row, batch: 4, accumulation: 1, planned_bytes: 13400 },
    suggested: { ...row, batch: 2, accumulation: 2, planned_bytes: 8100 },
  }
  const report = {
    id: 'memory',
    scope: 'train',
    state: 'ready',
    target: flow.target,
    plan: { ...row, batches: 8, total_epochs: 10 },
    effective: { training: { batch_size: 4, gradient_accumulation_steps: 1 } },
    estimates: {
      trainable: 33000,
      schedule: {
        checkpoint: 'off',
        policy: 'balanced',
        depth: 42,
        automatic: true,
        dynamic_offload: false,
        manual_blocks: 0,
        margin_bytes: 0,
        planned_bytes: 13400,
        available_bytes: 8400,
        shortfall_bytes: 5000,
      },
    },
    batch_offer: fit,
  } satisfies Check
  const next = batchAdjustment(flow, offline, report)!
  assert.deepEqual(next.nodes.find((n) => n.id === task.id)?.params, {
    ...task.params,
    'training.batch_size': 2,
    'training.gradient_accumulation_steps': 2,
  })
  assert.equal(task.params['training.batch_size'], 4)
  for (const patch of [
    { available_bytes: 8600 },
    { suggested: { ...fit.suggested, planned_bytes: 8401 } },
    { suggested: { ...fit.suggested, batch: 1 } },
    { suggested: { ...fit.suggested, partial: true } },
    { current: { ...fit.current, planned_bytes: 12200 } },
  ])
    assert.equal(
      batchAdjustment(flow, offline, { ...report, batch_offer: { ...fit, ...patch } }),
      undefined,
    )
})

test('批次复用同组实测，切换目标不修改原始输入，明确训练量差异', () => {
  const job: Tuning = {
    phase: 'complete',
    id: 'fixed',
    target: 'train',
    recommended: 'current',
    work: {
      goal: 'throughput',
      effective_batch: 4,
      batch: 1,
      accumulation: 1,
      requested_accumulation: 1,
      bucket: [1024, 1024],
      warmup: 2,
      measured: 5,
      source_plan: {
        batch: 1,
        accumulation: 1,
        steps_per_epoch: 9,
        total_steps: 90,
        examples: 9,
        dropped: 0,
        partial: false,
      },
    },
    batch_choices: {
      throughput: { id: 'batch_4' },
      balanced: {
        id: 'batch_2',
        saving: {
          reference: 'batch_4',
          saved_mib: 256,
          rate_ratio: 0.99,
          median_ratio: 1,
          threshold: 0.98,
        },
      },
      memory: null,
    },
  }
  const picked = rerankBatch(job, 'balanced')
  assert.equal(picked.recommended, 'batch_2')
  assert.equal(picked.saving?.saved_mib, 256)
  assert.equal(job.work?.goal, 'throughput')
  assert.equal(job.saving, undefined)
  assert.equal(rerankBatch(picked, 'memory').recommended, null)
  assert.equal(rerankBatch(picked, 'throughput').saving, undefined)
  assert.equal(rerankBatch({ ...job, phase: 'testing' }, 'balanced').work?.goal, 'throughput')
  assert.equal(
    batchImpact(job, {
      id: 'batch_2',
      changes: {},
      batch: 2,
      accumulation: 2,
      steps_per_epoch: 3,
      total_steps: 30,
      examples: 9,
      dropped: 0,
    }),
    '有效批量上限 1 → 4，每轮步数 9 → 3，总步数 90 → 30',
  )
  assert.equal(batchImpact(job, { id: 'batch_2', changes: {} }), '')
  const planned = { ...job.work!.source_plan!, dataset_stage_count: 2, total_epochs: 7 }
  assert.equal(
    batchImpact(
      { ...job, work: { ...job.work!, source_plan: planned } },
      {
        ...planned,
        id: 'batch_2',
        changes: {},
        batch: 2,
        accumulation: 2,
        total_epochs: 10,
        steps_per_epoch: 3,
      },
    ),
    '有效批量上限 1 → 4，总轮次 7 → 10',
  )
})

test('manual native FP8 decode and ConvRot comparisons retain the original storage and compute mode', () => {
  for (const key of ['fp8_decode', 'convrot'] as const) {
    const w = create()
    if (key === 'fp8_decode')
      Object.assign(rt(w).params, {
        'runtime.compute_mode': 'fast_bf16',
        'runtime.base_storage': 'fp8',
      })
    const before = effective(w, rt(w))
    const result = applyTrial(w, rt(w), w.target, offline, {
      id: `${key}_native`,
      it_per_sec: 1.01,
      changes: { [key]: 'legacy' },
    })
    const next = readWorkflow(JSON.stringify({ ...w, nodes: result.nodes, edges: result.edges }))
    assert.deepEqual(effective(next, rt(next)), { ...before, ['runtime.' + key]: 'legacy' })
  }
})

test('batch sweep only edits the active task and isolates a common batch input', () => {
  let w = create()
  const task = node(w, 'train')!
  w = { ...w, ...expandParts(w, task, specs, 'batch') }
  const key = 'training.batch_size'
  const original = fieldOwner(w, node(w, 'train')!, key, specs)
  assert.equal(original.kind, 'batch')
  w.nodes.push(newBlock('train', 0, 0, {}, 'second'))
  w.edges.push(link(original.id, 'second', 'batch'))
  const old = structuredClone(w)
  const candidate: Trial = {
    id: 'batch_2',
    it_per_sec: 2,
    changes: {},
    training: { batch_size: 2, gradient_accumulation_steps: 2 },
  }
  const out = applyTrial(w, rt(w), 'train', offline, candidate)
  assert.equal(out.isolated, true)
  const next = readWorkflow(JSON.stringify({ ...w, nodes: out.nodes, edges: out.edges }))
  assert.deepEqual(w, old)
  assert.equal(effective(next, node(next, 'train')!, specs)[key], 2)
  assert.equal(effective(next, node(next, 'train')!, specs)['training.gradient_accumulation_steps'], 2)
  assert.equal(fieldOwner(next, node(next, 'second')!, key, specs).id, original.id)
  assert.deepEqual(node(next, original.id)?.params, original.params)
  const invalid: Params[] = [{ batch_size: 0 }, { seed: 4 }, { gradient_accumulation_steps: 9 }]
  for (const training of invalid)
    assert.throws(() => applyTrial(w, rt(w), 'train', offline, { ...candidate, training }), /无法应用/)
})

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

test('second-pass measurements require support and only change the measured settings', () => {
  let w = create()
  const ctx = () => tuningContext(w, rt(w), offline)
  Object.assign(rt(w).params, {
    'runtime.compute_mode': 'fast_int8',
    'runtime.low_vram': false,
    'runtime.ffn_gate_cache': true,
    'runtime.device': 'cuda',
    'runtime.adaptive_cache': true,
  })
  assert.ok(ctx().canOptimize)
  const previous = structuredClone(offline)
  previous.capabilities.features = previous.capabilities.features.filter(
    (name) => name !== 'adaptive_tuning',
  )
  assert.equal(tuningContext(w, rt(w), previous).canOptimize, false)
  for (const params of [
    { 'runtime.device': 'cpu' },
    { 'runtime.low_vram': true },
    { 'runtime.compute_mode': 'deterministic' },
  ] as Params[]) {
    const saved = rt(w).params
    rt(w).params = { ...saved, ...params }
    assert.equal(ctx().canOptimize, false)
    rt(w).params = saved
  }
  w = { ...w, ...exposeKernels(w, rt(w), specs) }
  w = {
    ...w,
    ...expandParts(
      w,
      w.nodes.find((n) => n.kind === 'kernels')!,
      specs,
    ),
  }
  const patch = applyTrial(w, rt(w), 'train', offline, {
    changes: { ffn_gate_cache: false },
    id: 'gates',
    it_per_sec: 2,
  })
  const next = readWorkflow(JSON.stringify({ ...w, nodes: patch.nodes, edges: patch.edges }))
  const settings = effective(next, rt(next))
  assert.equal(settings['runtime.adaptive_cache'], true)
  assert.deepEqual(settings, { ...effective(w, rt(w)), 'runtime.ffn_gate_cache': false })
})
