import assert from 'node:assert/strict'
import test from 'node:test'
import { example, link, node, newBlock, offline } from '../src/flow/graph.ts'
import { preset, trainingTemplate, sliderTemplate } from '../src/flow/trainingTemplates.ts'
import { chooseSettings, type ChoiceContext } from '../src/flow/trainingChoices.ts'
import { previewReuse } from '../src/flow/trainingReuse.ts'
import { previewProjectionFix } from '../src/flow/projectionFix.ts'
import { effective, expandParts } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import type { Snapshot as RunSnapshot } from '../src/run/protocol.ts'
import type { Workflow } from '../src/flow/types.ts'

const facts: ChoiceContext = {
  target: 'train',
  base: 'moss_image_base',
  adapter: 'lora',
  budget_mib: 16303,
  formats: { 'FP8 E5M2': 252 },
  depth: 42,
  optimizer: 'muon',
  values: {
    'runtime.compute_mode': 'fast_bf16',
    'runtime.auto_offload': true,
    'training.precision': 'bf16',
    acceleration: 'auto',
  },
  reasons: ['FP8'],
}
function split(w: Workflow, kind: string, part: string) {
  return {
    ...w,
    ...expandParts(
      w,
      w.nodes.find((n) => n.kind === kind)!,
      offline.capabilities.nodes,
      part,
    ),
  }
}
function choice(w: Workflow, id: string, context?: ChoiceContext) {
  return chooseSettings(w, offline, context).plan.options.find((o) => o.id === id)!
}
test('MOSS suggestions use the regular recipe and only attach requested optional inputs', () => {
  const w = example(),
    copy = structuredClone(w)
  const s = chooseSettings(w, offline, facts)
  assert.deepEqual(w, copy)
  assert.deepEqual([...s.picked], ['hardware', 'rank', 'layers', 'learning'])
  const total = s.choices.find((o) => o.id === 'duration')!.rows[0]
  assert.equal(total.before, '100 步')
  assert.equal(total.after, '50 轮')
  const { next, added } = previewReuse(s.plan, s.picked)
  assert.deepEqual(
    added.map((n) => n.kind),
    ['runtime', 'optimizer'],
  )
  const a = node(next, 'adapter')!.params
  assert.equal(a['lora.rank'], 32)
  assert.equal(a['lora.alpha'], 128)
  assert.deepEqual(
    a['lora.blocks'],
    Array.from({ length: 32 }, (_, i) => i + 10),
  )
  const rt = added[0]
  assert.equal(rt.acceleration, 'auto')
  assert.equal(rt.params['runtime.compute_mode'], 'fast_bf16')
  assert.equal(rt.params['runtime.base_storage'], undefined)
  assert.equal(added[1].params['training.warmup_ratio'], 0.05)
  assert.equal(added[1].params['training.learning_rate'], 0.00005)
  for (const k of ['model', 'train', 'dataset', 'subset', 'output'])
    assert.deepEqual(node(next, k), node(w, k))
  assert.deepEqual(w, copy)
  assert.doesNotThrow(() => exchange(next, 'test'))
  const repeat = chooseSettings(next, offline, facts)
  assert.equal(repeat.picked.size, 0)
})
test('all training and slider recipes retain their own conventions', () => {
  for (const base of ['moss_image_base', 'moss_image_sft', 'anima', 'krea2'] as const) {
    for (const r of [
      trainingTemplate(base, '常规训练'),
      trainingTemplate(base, '快速试训'),
      sliderTemplate(base),
    ]) {
      const flow = r.create()
      const advice = chooseSettings(flow, offline)
      assert.equal(advice.choices.length, 0, r.title)
      assert.equal(advice.title, r.title)
      assert.match(
        advice.unchanged.find((o) => o.id === 'learning')!.note!,
        base.startsWith('moss') ? /Muon/ : /AdamW/,
      )
    }
  }
})
test('manual values are not picked; old conditional values stay in the split owner draft', () => {
  let w = preset()
  const opt = node(w, 'optimizer')!
  Object.assign(opt.params, {
    'training.optimizer': 'adamw',
    'training.learning_rate': 0.00031,
    'training.beta1': 0.8,
    'training.warmup_steps': 3,
  })
  w = split(split(w, 'optimizer', 'schedule'), 'schedule', 'warmup')
  node(w, 'adapter')!.params['lora.rank'] = 8
  const s = chooseSettings(w, offline)
  for (const key of ['rank', 'batch', 'duration', 'learning']) assert.ok(!s.picked.has(key))
  const current = structuredClone(w)
  const { next } = previewReuse(s.plan, new Set(['learning']))
  const values = effective(next, node(next, 'optimizer')!)
  assert.equal(values['training.optimizer'], 'muon')
  assert.equal(values['training.beta1'], undefined)
  assert.equal(values['training.warmup_steps'], 1)
  assert.equal(values['training.warmup_ratio'], undefined)
  assert.equal(node(next, 'optimizer')!.inactive?.['training.beta1'], 0.8)
  assert.equal(node(next, 'train')!.params['training.max_steps'], 20)
  assert.deepEqual(current, w)
  assert.notEqual(node(next, 'adapter')!.params['lora.rank'], 32)
})
test('shared sources, multi-target roots and resume cannot be overwritten by a suggestion', () => {
  const shared = example()
  shared.nodes.push(newBlock('value', 0, 0, { 'lora.rank': 8 }, 'pin'))
  shared.edges.push(link('pin', 'adapter', 'value'))
  assert.match(choice(shared, 'rank').reason!, /共享/)
  const multiple = example()
  multiple.nodes.push(newBlock('train', 0, 500, {}, 'other'))
  multiple.edges.push(link('adapter', 'other', 'adapted'))
  assert.match(choice(multiple, 'layers').reason!, /多个训练目标/)
  const w = example()
  w.nodes.push(newBlock('state', 0, 0, {}, 'resume'))
  w.edges.push(link('resume', 'train', 'initial', 'state'))
  assert.throws(() => chooseSettings(w, offline), /续训/)
  assert.match(choice(example(), 'layers', { ...facts, depth: 2 }).reason!, /实际层数/)
})
test('keep custom acceleration, attached operators, DoRA, LoKr and Prodigy units safe', () => {
  const w = preset()
  const r = node(w, 'runtime')!
  r.params = {
    'runtime.compute_mode': 'fast_int8',
    'runtime.int8_gemm': 'auto',
    'runtime.base_storage': 'int8',
  }
  r.acceleration = 'speed'
  node(w, 'adapter')!.params['lora.dora'] = true
  node(w, 'optimizer')!.params['training.optimizer'] = 'prodigy'
  assert.match(choice(w, 'rank').reason!, /DoRA/)
  assert.match(choice(w, 'learning').reason!, /Prodigy/)
  assert.match(choice(w, 'hardware', facts).reason!, /算子/)
  const k = example()
  node(k, 'adapter')!.params = { 'components.adapter': 'lokr', 'lokr.rank': 0 }
  const ad = chooseSettings(k, offline)
  assert.ok(!ad.plan.options.some((o) => o.id === 'rank' || o.id === 'layers'))
  assert.throws(() => chooseSettings(k, offline, facts), /变化/)
  assert.throws(
    () => chooseSettings(example(), offline, { ...facts, values: { 'output.name': 'x' } }),
    /未知/,
  )
})
test('projection fixes match automatic selection and park only incompatible operators on their owner', () => {
  const values = { 'runtime.compute_mode': 'fast_bf16', 'runtime.base_storage': 'native' }
  let w = trainingTemplate('moss_image_base').create()
  const n = node(w, 'runtime')!
  n.acceleration = 'memory'
  Object.assign(n.params, {
    'runtime.int8_gemm': 'fused',
    'runtime.moss_int8_split': true,
    'runtime.vram_budget_gib': 10,
    'runtime.kernel_mode': 'auto',
  })
  w = split(split(w, 'runtime', 'precision'), 'precision', 'kernels')
  const copy = structuredClone(w)
  const a = chooseSettings(w, offline, { ...facts, values, adjustment: true })
  assert.equal(a.picked.has('hardware'), false)
  assert.equal(a.explicit.has('hardware'), true)
  const viaPicker = previewReuse(a.plan, new Set(['hardware']))
  const { next, changes } = previewProjectionFix(w, offline, values)
  assert.deepEqual(next, viaPicker.next)
  assert.equal(changes.length, 4)
  const rt = node(next, 'runtime')!
  const p = effective(next, rt)
  assert.equal(rt.acceleration, 'memory')
  assert.equal(p['runtime.vram_budget_gib'], 10)
  assert.equal(p['runtime.compute_mode'], 'fast_bf16')
  assert.equal(p['runtime.base_storage'], 'native')
  assert.equal(p['runtime.int8_gemm'], undefined)
  assert.equal(p['runtime.moss_int8_split'], undefined)
  assert.equal(next.nodes.find((n) => n.kind === 'kernels')!.inactive?.['runtime.int8_gemm'], 'fused')
  assert.deepEqual(w, copy)
  assert.throws(() => previewProjectionFix(w, offline, { ...values, 'training.learning_rate': 1 }))
  assert.throws(() => previewProjectionFix(w, offline, { 'runtime.compute_mode': 'deterministic' }))
  assert.throws(() => previewProjectionFix(next, offline, values))
})
test('switching the base can turn off stale optional GEMMs without changing precision', () => {
  const w = trainingTemplate('anima').create()
  const n = node(w, 'runtime')!
  Object.assign(n.params, { 'runtime.nvfp4_forward': true, 'runtime.fp8_gemm': 'forward' })
  const changes = { 'runtime.nvfp4_forward': false, 'runtime.fp8_gemm': 'off' }
  const { next } = previewProjectionFix(w, offline, changes)
  assert.deepEqual(node(next, 'runtime')!.params, { ...n.params, ...changes })
  assert.throws(() => previewProjectionFix(next, offline, { 'runtime.nvfp4_forward': true }))
})
test('a rotation conflict only disables channel separation and refuses shared runtime changes', () => {
  const w = trainingTemplate('moss_image_base').create()
  const n = node(w, 'runtime')!
  n.params['runtime.moss_int8_split'] = true
  const values = { 'runtime.moss_int8_split': false }
  const { next } = previewProjectionFix(w, offline, values)
  assert.deepEqual(node(next, 'runtime')!.params, { ...n.params, ...values })
  const multi = structuredClone(w)
  multi.nodes.push(newBlock('train', 0, 500, {}, 'second'))
  multi.edges.push(link(n.id, 'second', 'runtime'))
  assert.throws(() => previewProjectionFix(multi, offline, values), /多个训练目标/)
})
test('hardware choices go through connected precision nodes, never the host or another branch', () => {
  let w = preset()
  const r = node(w, 'runtime')!
  r.acceleration = 'auto'
  r.params = {
    'runtime.compute_mode': 'fast_int8',
    'runtime.base_storage': 'int8',
    'training.precision': 'bf16',
    'runtime.vram_budget_gib': 12,
  }
  w = split(w, 'runtime', 'precision')
  const p = chooseSettings(w, offline, { ...facts, values: { 'runtime.compute_mode': 'fast_bf16' } })
  assert.equal(p.explicit.has('hardware'), true)
  assert.equal(p.picked.has('hardware'), false)
  const { next } = previewReuse(p.plan, new Set(['hardware']))
  // The disconnected fallback on the parent survives. Only the child's value is submitted.
  assert.equal(node(next, 'runtime')!.params['runtime.compute_mode'], 'fast_int8')
  assert.equal(node(exchange(next, 'test'), 'runtime')!.params['runtime.compute_mode'], undefined)
  assert.equal(next.nodes.find((n) => n.kind === 'precision')!.params['runtime.compute_mode'], 'fast_bf16')
  assert.equal(effective(next, node(next, 'runtime')!)['runtime.vram_budget_gib'], 12)
})
test('history picks no paths, prompts or engine-specific previous acceleration and always leaves batch and duration opt-in', () => {
  const w = example()
  const record = {
    flow: preset(),
    target: 'train',
    config: {
      training: {
        optimizer: 'muon',
        learning_rate: 0.00015,
        batch_size: 2,
        gradient_accumulation_steps: 2,
        max_steps: 100,
        max_epochs: 45,
      },
      lora: { rank: 16, alpha: 64 },
      runtime: { device: 'cpu' },
      data: { directory: '@old' },
      output: { parent: '@old' },
    },
  } as unknown as RunSnapshot
  const p = chooseSettings(
    w,
    offline,
    { ...facts, previous: { id: 'abc', name: 'local', steps: 600, optimizer: 'muon' } },
    record,
  )
  assert.ok(!p.picked.has('duration') && !p.picked.has('batch'))
  assert.ok(!p.plan.options.some((o) => ['dataset', 'output', 'prompts', 'runtime'].includes(o.id)))
  const { next } = previewReuse(p.plan, new Set(['hardware', 'batch', 'duration', 'rank', 'lr']))
  assert.equal(node(next, 'train')!.params['training.max_epochs'], 45)
  assert.equal(node(next, 'train')!.params['training.max_steps'], undefined)
  assert.equal(node(next, 'train')!.params['training.batch_size'], 2)
  assert.equal(node(next, 'adapter')!.params['lora.alpha'], 64)
  assert.deepEqual(node(next, 'output'), node(w, 'output'))
  assert.deepEqual(node(next, 'subset'), node(w, 'subset'))
  assert.equal(next.nodes.find((n) => n.kind === 'runtime')!.params['runtime.compute_mode'], 'fast_bf16')
  assert.equal(next.nodes.find((n) => n.kind === 'optimizer')!.params['training.learning_rate'], 0.00015)
})
