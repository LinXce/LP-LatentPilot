import assert from 'node:assert/strict'
import test from 'node:test'
import {
  changePolicy,
  directOperators,
  explainSaving,
  followsPolicy,
  policyOf,
  policies,
  validateOperatorRoutes,
  type AccelerationPlan,
} from '../src/flow/acceleration.ts'
import { exchange } from '../src/flow/documents.ts'
import { checkpointChoice, checkpointChange, checkpointDefault } from '../src/flow/checkpointMode.ts'
import { effectiveParameters } from '../src/flow/effectiveParameters.ts'
import { link, newBlock, node, offline, readWorkflow } from '../src/flow/graph.ts'
import { effective, expandParts, exposeKernels, mergeParts, parts } from '../src/flow/modules.ts'
import { operatorIssues } from '../src/flow/operatorChecks.ts'
import { fieldOwner } from '../src/flow/preparation.ts'
import { fragment } from '../src/flow/presets.ts'
import { trainingTemplate } from '../src/flow/trainingTemplates.ts'
import { applyTrial } from '../src/flow/tuning.ts'
import { height, layout, socketY } from '../src/flow/visual.ts'
import type { Workflow } from '../src/flow/types.ts'

const specs = offline.capabilities.nodes
test('同组测速给出平均与中位速度变化以及已保留显存差额', () => {
  const sample = {
    reference: 'current',
    saved_mib: 320,
    rate_ratio: 0.98,
    median_ratio: 1.012,
    threshold: 0.98,
  }
  assert.match(explainSaving(sample), /当前方案.*已保留显存峰值少 320 MiB.*平均速度 -2%.*中位速度 \+1.2%/)
  assert.match(
    explainSaving({ ...sample, reference: 'flash', median_ratio: 0.999999999 }),
    /速度方案.*中位速度 0%/,
  )
})
const create = () => trainingTemplate('moss_image_base').create()
const host = (w: Workflow) => node(w, 'runtime')!
const mode = 'runtime.compute_mode'
const fields = {
  lora_kernel: 'runtime.lora_backward',
  int8_kernel: 'runtime.int8_gemm',
  ffn_kernel: 'runtime.ffn_chunk_rows',
  attention_kernel: 'runtime.attention_backend',
  norm_kernel: 'runtime.norm_rope',
  transfer: 'runtime.weight_prefetch',
}
function split(w: Workflow, kind?: string) {
  return { ...w, ...expandParts(w, host(w), specs, kind) }
}

test('auto recomputation is one setting and explicit old booleans survive strategy changes', () => {
  const rt = host(create())
  const pref = 'runtime.adaptive_cache_policy'
  assert.equal(checkpointChoice(rt), 'auto')
  const speed = { ...rt, acceleration: 'speed' as const }
  assert.equal(checkpointDefault(speed, pref, 'balanced'), 'speed')
  for (const flag of [true, false]) {
    const manual = { ...rt, ...checkpointChange(rt, flag) }
    assert.equal(checkpointChoice({ ...manual, acceleration: 'speed' }), String(flag))
    const automatic = { ...manual, ...checkpointChange(manual, 'auto'), acceleration: 'custom' as const }
    assert.equal(checkpointChoice(automatic), 'auto')
    assert.equal(automatic.params['training.gradient_checkpointing'], undefined)
    const reset = { ...automatic, ...checkpointChange(automatic) }
    assert.equal(checkpointChoice(reset), 'true')
    assert.equal(reset.params['runtime.auto_checkpoint'], undefined)
    assert.equal(checkpointChoice({ ...automatic, ...checkpointChange(automatic, flag) }), String(flag))
    assert.equal(
      checkpointChoice({ ...automatic, ...checkpointChange(automatic), acceleration: 'auto' }),
      'auto',
    )
  }
})

test('a shared checkpoint flag overrides auto on submission and keeps the local choice', () => {
  const w = create()
  const rt = host(w)
  Object.assign(rt, checkpointChange(rt, 'auto'))
  for (const value of [true, false]) {
    const src = newBlock('value', 0, 0, { 'training.gradient_checkpointing': value })
    const linked = { ...w, nodes: [...w.nodes, src], edges: [...w.edges, link(src.id, rt.id, 'value')] }
    const actual = effective(linked, rt)
    assert.equal(actual['training.gradient_checkpointing'], value)
    assert.equal(actual['runtime.auto_checkpoint'], undefined)
    assert.equal(host(exchange(linked, 'test')).params['runtime.auto_checkpoint'], undefined)
    assert.equal(rt.params['runtime.auto_checkpoint'], true)
  }
})

test('every starter recipe exposes the policy and old workflows keep manual defaults', () => {
  assert.deepEqual(specs.runtime.strategies, Object.keys(policies))
  assert.equal(specs.runtime.title, '训练加速')
  for (const base of ['moss_image_base', 'moss_image_sft', 'anima', 'krea2'] as const) {
    for (const use of ['快速试训', '常规训练'] as const) {
      const w = trainingTemplate(base, use).create()
      assert.equal(policyOf(host(w)), 'auto')
      assert.equal(checkpointChoice(host(w)), 'auto')
      assert.equal(w.nodes.filter((n) => n.kind === 'runtime').length, 1)
      assert.ok(w.edges.some((e) => e.port === 'runtime' && e.target === w.target))
    }
  }
  const w = create()
  delete host(w).acceleration
  assert.equal(policyOf(host(readWorkflow(JSON.stringify(w)))), 'custom')
  assert.equal(host(exchange(w, 'test')).acceleration, undefined)
  assert.throws(
    () =>
      readWorkflow(JSON.stringify({ ...w, nodes: w.nodes.map((n) => ({ ...n, acceleration: 'auto' })) })),
    /加速策略/,
  )
  assert.throws(
    () =>
      readWorkflow(
        JSON.stringify({
          ...w,
          nodes: w.nodes.map((n) => (n.kind === 'runtime' ? { ...n, acceleration: 'bogus' } : n)),
        }),
      ),
    /加速策略/,
  )
})

test('changing numerical policies restores inline overrides while respecting manual edits', () => {
  const w = create(),
    r = host(w)
  r.params['runtime.int8_gemm'] = 'fused'
  r.params['runtime.kernel_mode'] = 'experimental'
  const before = structuredClone(r.params)
  Object.assign(r, changePolicy(w, r, 'precision'))
  assert.equal(r.params[mode], 'fast_bf16')
  assert.equal(r.inactive?.['runtime.int8_gemm'], 'fused')
  Object.assign(r, changePolicy(w, r, 'compatible'))
  assert.equal(r.params[mode], 'fast_int8')
  assert.equal(r.params['runtime.kernel_mode'], 'legacy')
  Object.assign(r, changePolicy(w, r, 'speed'))
  assert.deepEqual(r.params, before)
  Object.assign(r, changePolicy(w, r, 'precision'))
  r.params[mode] = 'deterministic'
  Object.assign(r, changePolicy(w, r, 'auto'))
  assert.equal(r.params[mode], 'deterministic')
  assert.equal(followsPolicy(r, mode), false)
  delete r.params[mode]
  assert.equal(followsPolicy(r, mode), true)
})

test('six independent operator nodes feed one host and preserve settings through layout, export and merge', () => {
  let w = create()
  Object.assign(host(w).params, {
    'runtime.lora_backward': 'legacy',
    'runtime.int8_gemm': 'fused',
    'runtime.ffn_chunk_rows': 4096,
    'runtime.attention_backend': 'efficient',
    'runtime.norm_rope': 'legacy',
    'runtime.weight_prefetch': 'off',
  })
  const original = structuredClone(host(w).params)
  for (const kind of directOperators) w = split(w, kind)
  assert.equal(parts(w, host(w), specs).filter((p) => p.source).length, 6)
  assert.ok(!w.nodes.some((n) => ['kernels', 'precision'].includes(n.kind)))
  const output = exchange(w, 'test')
  const placed = layout(w)
  for (const [kind, field] of Object.entries(fields)) {
    const owner = fieldOwner(w, host(w), field, specs)
    assert.equal(owner.kind, kind)
    assert.equal(output.nodes.filter((n) => field in n.params).length, 1)
    assert.ok(placed.find((n) => n.id === owner.id)!.x < placed.find((n) => n.id === 'runtime')!.x)
  }
  for (const folded of [true, false]) {
    const r = { ...host(w), folded }
    const y = specs.runtime.inputs.filter((p) => p.module).map((pin, i) => socketY(r, 'in', i, pin.id))
    assert.equal(new Set(y).size, 8)
    assert.ok(Math.max(...y) < height(r))
  }
  const group = fragment(
    w,
    w.nodes.filter((n) => directOperators.includes(n.kind) || n.kind === 'runtime'),
    '算子组',
    offline,
    {},
  )
  assert.equal(host(group).acceleration, 'auto')
  assert.equal(group.edges.length, 6)
  w = readWorkflow(JSON.stringify(w))
  assert.deepEqual(effective(w, host(w)), original)
  w = { ...w, ...mergeParts(w, host(w), specs) }
  assert.deepEqual(host(w).params, original)
})

function followComputePolicy() {
  const w = trainingTemplate('moss_image_base', '快速试训').create()
  delete host(w).params[mode]
  return w
}

test('splitting all modules preserves an implicit compute mode and hidden operator drafts', () => {
  let w = followComputePolicy()
  const key = fields.attention_kernel
  host(w).params[key] = 'efficient'
  w = split(w)
  const precision = fieldOwner(w, host(w), mode, specs)
  assert.equal(precision.kind, 'precision')
  assert.equal(followsPolicy(precision, mode, w), true)
  const attention = fieldOwner(w, host(w), key, specs)
  attention.params[key] = 'flash'
  assert.deepEqual(operatorIssues(w, node(w, w.target)!, specs), [])
  w = { ...w, ...mergeParts(w, host(w), specs, 'precision') }
  assert.equal(host(w).params[key], 'efficient')
  assert.equal(effective(w, host(w))[key], 'flash')
  w = { ...w, ...mergeParts(w, host(w), specs) }
  assert.equal(host(w).params[key], 'flash')
  assert.equal(host(w).params[mode], undefined)
})

test('direct overrides work alongside an old precision group and conflicting wires are rejected', () => {
  let w = create()
  const key = fields.attention_kernel
  host(w).params[key] = 'efficient'
  w = { ...w, ...exposeKernels(w, host(w), specs) }
  const parent = w.nodes.find((n) => n.kind === 'kernels')!
  w = split(w, 'attention_kernel')
  const child = fieldOwner(w, host(w), key, specs)
  assert.equal(child.params[key], 'efficient')
  child.params[key] = 'flash'
  assert.equal(effective(w, host(w))[key], 'flash')
  assert.equal(parent.params[key], 'efficient')
  const duplicate = { ...w, edges: [...w.edges, link(child.id, parent.id, child.kind)] }
  assert.throws(() => validateOperatorRoutes(duplicate, specs), /已有连线/)
  assert.throws(() => expandParts(w, parent, specs, child.kind), /已有连线/)
  const next = { ...w, ...mergeParts(w, host(w), specs, child.kind) }
  assert.equal(effective(next, host(next))[key], 'flash')
  assert.equal(fieldOwner(next, host(next), key, specs).id, parent.id)
  const shared = {
    ...w,
    nodes: [...w.nodes, newBlock('precision', 0, 0, {}, 'p2')],
    edges: [...w.edges, link(parent.id, 'p2', 'kernels')],
  }
  assert.throws(() => mergeParts(shared, host(shared), specs, child.kind), /共用/)
})

test('auto defers BF16 capability to preflight but never assumes INT8 or ignores explicit CPU', () => {
  const w = split(followComputePolicy(), 'attention_kernel')
  const task = node(w, w.target)!
  fieldOwner(w, host(w), fields.attention_kernel, specs).params[fields.attention_kernel] = 'flash'
  assert.deepEqual(operatorIssues(w, task, specs), [])
  host(w).params['runtime.int8_gemm'] = 'fused'
  assert.equal(operatorIssues(w, task, specs)[0].field, fields.int8_kernel)
  host(w).params['runtime.device'] = 'cpu'
  assert.ok(operatorIssues(w, task, specs).some((e) => e.field === fields.attention_kernel))
})

test('the rule baseline and a measured override both respect an old aggregate owner', () => {
  let w = create()
  w = { ...w, ...exposeKernels(w, host(w), specs) }
  const key = fields.attention_kernel
  const container = fieldOwner(w, host(w), key, specs)
  const plan: AccelerationPlan = {
    node: 'runtime',
    strategy: 'auto',
    source: 'rules',
    machine: null,
    budget_mib: 6144,
    model: 'moss_image_base',
    adapter: 'lora',
    mode: 'fast_int8',
    locked: [],
    changes: { ffn_gate_cache: false, ffn_chunk_rows: 4096 },
    operators: [],
    reasons: [],
  }
  const result = applyTrial(
    w,
    host(w),
    w.target,
    offline,
    { id: 'attention', it_per_sec: 2, changes: { attention_backend: 'efficient' } },
    plan,
  )
  const next = { ...w, ...result }
  const fieldsNow = node(next, container.id)!.params
  assert.equal(fieldsNow[key], 'efficient')
  assert.equal(fieldsNow['runtime.ffn_chunk_rows'], 4096)
  assert.equal(fieldsNow['runtime.ffn_gate_cache'], false)
  assert.equal(host(next).acceleration, 'custom')
  assert.equal(fields.ffn_kernel in host(next).params, false)
  assert.equal(key in container.params, false)
  const measured = { attention_backend: 'efficient' }
  const rows = effectiveParameters(
    {
      id: 'auto',
      scope: 'train',
      state: 'ready',
      sources: { [key]: container.id, [fields.ffn_kernel]: container.id, [mode]: 'runtime' },
      effective: { runtime: { ...measured, ...plan.changes, compute_mode: 'fast_int8' } },
      acceleration: {
        ...plan,
        source: 'history',
        changes: { ...plan.changes, ...measured },
        evidence: {
          changes: measured,
          repeats: 2,
          compared: 2,
          it_per_sec: 2,
          median_it_per_sec: 2,
          peak_reserved_mib: 5150,
          measured_at: 1,
          multi_bucket: false,
        },
      },
    },
    w,
    specs,
  )
  assert.deepEqual(
    rows.map((r) => r.name),
    ['训练加速 · 本机测速', '训练加速 · 策略', '训练加速'],
  )
  assert.equal(rows[0].src, container.id)
})

test('applying an explicit result pins the measured baseline only on the selected branch', () => {
  const w = split(create(), 'attention_kernel')
  w.nodes.push(newBlock('train', 0, 0, {}, 'sibling'))
  w.edges.push(link('runtime', 'sibling', 'runtime'))
  const original = structuredClone(w)
  const plan: AccelerationPlan = {
    node: 'runtime',
    strategy: 'auto',
    source: 'rules',
    machine: null,
    budget_mib: 8192,
    model: 'moss_image_base',
    adapter: 'lora',
    mode: 'fast_int8',
    locked: [],
    changes: {
      activation_cache_mib: 512,
      auto_checkpoint: true,
      adaptive_cache: true,
      adaptive_cache_policy: 'speed',
    },
    operators: [],
    reasons: [],
  }
  const result = applyTrial(
    w,
    host(w),
    w.target,
    offline,
    { id: 'attention', it_per_sec: 2, changes: { attention_backend: 'efficient' } },
    plan,
  )
  assert.equal(result.isolated, true)
  assert.deepEqual(w, original)
  const next = { ...w, ...result }
  const active = node(next, result.runtime)!
  assert.equal(active.acceleration, 'custom')
  assert.equal(active.params['runtime.activation_cache_mib'], 512)
  assert.equal(checkpointChoice(active), 'auto')
  assert.equal(active.params['runtime.adaptive_cache_policy'], 'speed')
  assert.throws(
    () =>
      applyTrial(
        w,
        host(w),
        w.target,
        offline,
        { id: 'attention', it_per_sec: 2, changes: { auto_checkpoint: false } },
        plan,
      ),
    /无法应用此测速参数/,
  )
  assert.equal(effective(next, active)[fields.attention_kernel], 'efficient')
  assert.equal(host(next).acceleration, 'auto')
  assert.deepEqual(effective(next, host(next)), effective(w, host(w)))
  assert.throws(
    () =>
      applyTrial(
        w,
        host(w),
        w.target,
        offline,
        { id: 'attention', it_per_sec: 2, changes: { attention_backend: 'flash' } },
        { ...plan, strategy: 'speed' },
      ),
    /重新测速/,
  )
})
