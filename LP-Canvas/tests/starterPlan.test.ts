import assert from 'node:assert/strict'
import test from 'node:test'
import { checkpointChoice } from '../src/flow/checkpointMode.ts'
import { exchange } from '../src/flow/documents.ts'
import { node, offline, readWorkflow } from '../src/flow/graph.ts'
import { starterPlan } from '../src/flow/starterPlan.ts'
import { templates } from '../src/flow/templates.ts'
import { defaultWorkflow } from '../src/flow/trainingTemplates.ts'
import { effective } from '../src/flow/modules.ts'
import { promptList } from '../src/flow/promptRows.ts'
import { hints } from '../src/flow/hints.ts'
import type { Workflow } from '../src/flow/types.ts'

const starters = templates.filter((t) => t.start)
const params = (w: Workflow, id: string) => node(w, id)!.params
const submit = (w: Workflow) =>
  exchange(readWorkflow(JSON.stringify(w)), offline.capabilities.engine_version)

test('first launch and all starter graphs submit editable prompts with automatic sampling off', () => {
  const single = templates.find((t) => t.title === 'MOSS 单任务')!
  const initial = defaultWorkflow()
  assert.deepEqual({ ...single.create(), id: initial.id }, initial)
  for (const t of [single, ...starters]) {
    const source = t.create()
    const w = submit(source)
    const sample = node(w, 'sample')!
    assert.equal(w.nodes.filter((n) => n.kind === 'sample').length, 1, t.title)
    assert.equal(w.nodes.filter((n) => n.kind === 'prompts').length, 1, t.title)
    assert.deepEqual(
      w.edges.filter((e) => e.target === sample.id).map((e) => [e.source, e.port]),
      [
        [w.target, 'sample'],
        ['prompts', 'prompts'],
      ],
      t.title,
    )
    const values = effective(w, sample)
    assert.equal(values['sample.enabled'], false, t.title)
    assert.ok(String(values['sample.negative_prompt'] ?? '').trim(), t.title)
    const [first] = promptList(values['sample.prompts'])
    assert.ok(
      typeof first === 'object' && first.prompt.trim() && first.width > 0 && first.height > 0,
      t.title,
    )
    const slider = structuredClone(node(w, 'slider')?.params)
    sample.params['sample.enabled'] = true
    first.prompt = 'changed'
    assert.equal(params(submit(w), 'sample')['sample.enabled'], true)
    assert.deepEqual(node(w, 'slider')?.params, slider)
    assert.deepEqual(t.create().nodes, source.nodes, t.title)
  }
  const demo = templates.find((t) => t.title === 'MOSS · 训练中采样')!.create()
  assert.equal(params(demo, 'sample')['sample.every_steps'], 10)
  assert.notEqual(params(demo, 'sample')['sample.enabled'], false)
})

test('missing prompts only block a sampler when it is enabled', () => {
  const w = defaultWorkflow()
  const sampler = node(w, 'sample')!
  const prompts = node(w, 'prompts')!
  const fields = offline.catalogs['moss_image_base/lora'].fields
  const issues = () =>
    [sampler, prompts].flatMap((n) => hints(w, n, offline.capabilities.nodes[n.kind], fields))
  prompts.params['sample.prompts'] = []
  Object.assign(sampler.params, { 'sample.at_end': false, 'sample.use_ema': true })
  assert.deepEqual(issues(), [])
  sampler.params['sample.enabled'] = true
  assert.deepEqual(
    issues()
      .map((x) => x.field)
      .sort(),
    ['sample.at_end', 'sample.prompts', 'sample.use_ema'],
  )
})

test('main previews resolve module fields and match the quick menu defaults for all 12 starters', () => {
  assert.equal(starters.length, 12)
  for (const t of starters) {
    const w = t.create()
    const base = t.profiles![0].split('/')[0]
    const moss = base.startsWith('moss_')
    const slider = t.start!.purpose === 'Slider LoRA'
    const trial = t.start!.purpose === '快速试训'
    const plan = starterPlan(w, offline)
    assert.deepEqual(plan.graph, w)
    assert.deepEqual(submit(plan.graph), submit(w))
    assert.equal(plan.size, '1024')
    assert.equal(plan.samplingOff, true)
    assert.equal(plan.optimizer, moss ? 'Muon' : 'AdamW')
    assert.equal(plan.duration, slider ? '100 步' : trial ? '20 步' : moss ? '50 轮' : '10 轮')
    assert.equal(
      plan.save,
      slider ? '每 50 步保存' : trial ? '每 10 步保存' : moss ? '每 4 轮保存' : '每 2 轮保存',
    )
    assert.equal(plan.direction?.key, slider ? 'paired' : undefined)
    if (moss && !slider) {
      assert.equal(params(plan.graph, 'train')['training.batch_size'], 1)
      assert.equal(params(plan.graph, 'train')['training.gradient_accumulation_steps'], 1)
    }
    assert.equal(plan.policy, 'auto')
    assert.equal(checkpointChoice(node(w, 'runtime')!), 'auto')
    if (!moss && !slider) assert.match(plan.scope, /注意力/)
    if (slider) assert.equal(plan.rank, 'Rank 8 / Alpha 8')
  }
})

test('MOSS trials use the regular model, projections, optimizer and acceleration with step-based saves', () => {
  for (const variant of ['Base', 'SFT']) {
    const [quick, regular] = starters.filter((t) => t.start!.variant === variant).map((t) => t.create())
    for (const id of ['model', 'adapter', 'subset', 'dataset', 'runtime']) {
      assert.deepEqual(params(quick, id), params(regular, id))
    }
    assert.deepEqual(quick.edges, regular.edges)
    for (const graph of [quick, regular]) {
      const plan = starterPlan(graph, offline)
      assert.match(plan.scope, /10–41 层，全部投影/)
      assert.equal(plan.rank, 'Rank 32 / Alpha 128')
      assert.equal(plan.rate, '0.00005')
      assert.equal(plan.warmup, graph === quick ? '预热 1 步' : '预热 5%')
      const rt = params(graph, 'runtime')
      assert.equal(rt['runtime.base_storage'], 'int8')
      assert.equal(rt['runtime.compute_mode'], 'fast_int8')
      assert.equal(rt['runtime.auto_offload'], true)
      for (const field of [
        'training.gradient_checkpointing',
        'runtime.auto_checkpoint',
        'runtime.train_reserve_gib',
        'runtime.activation_offload',
      ])
        assert.ok(!(field in rt), field)
    }
    assert.ok(!('training.warmup_ratio' in params(quick, 'optimizer')))
    assert.ok(!('training.warmup_steps' in params(regular, 'optimizer')))
  }
})

test('direction and acceleration selections leave batch and other training fields untouched', () => {
  for (const t of starters) {
    const source = t.create()
    const original = structuredClone(source)
    for (const policy of ['speed', 'memory', 'auto'] as const) {
      const plan = starterPlan(source, offline, { policy, direction: 'text' })
      const submitted = submit(plan.graph)
      const expected = submit(original)
      node(expected, 'runtime')!.acceleration = policy
      if (t.start!.purpose === 'Slider LoRA') params(expected, 'slider')['data.slider_mode'] = 'text'
      assert.deepEqual(submitted, expected)
      assert.deepEqual(source, original)
    }
    assert.deepEqual(starterPlan(source, offline).graph, original)
  }
})

test('preview follows the active engine defaults and only offers supported choices', () => {
  const catalog = structuredClone(offline)
  const fields = catalog.catalogs['anima/lora'].fields
  fields['training.optimizer'].default = 'muon'
  fields['training.learning_rate'].default = 0.00033
  fields['lora.rank'].default = 47
  fields['data.slider_mode'].choices = ['paired']
  catalog.capabilities.nodes.runtime.strategies = ['auto', 'memory']
  const anima = starters.filter((t) => t.profiles![0] === 'anima/lora')
  const trial = starterPlan(anima[0].create(), catalog, { policy: 'speed' })
  assert.equal(trial.policy, 'auto')
  assert.equal(trial.optimizer, 'Muon')
  assert.equal(trial.rate, '0.00033')
  assert.match(trial.rank, /Rank 47/)
  assert.ok(!('training.optimizer' in params(trial.graph, 'optimizer')))
  delete catalog.capabilities.nodes.runtime.strategies
  const slider = starterPlan(anima[2].create(), catalog, { direction: 'text', policy: 'speed' })
  assert.equal(slider.modes.length, 0)
  assert.equal(node(submit(slider.graph), 'runtime')!.acceleration, undefined)
  assert.equal(slider.direction?.key, 'paired')
})
