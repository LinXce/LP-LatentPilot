import test from 'node:test'
import assert from 'node:assert/strict'
import { example, link, modelChain, newBlock, node, upstream } from '../src/flow/graph.ts'
import { appendStage } from '../src/flow/stages.ts'
import { trialCopy, trialPlan } from '../src/flow/trial.ts'
import { templates } from '../src/flow/templates.ts'
import { effective } from '../src/flow/modules.ts'

test('trial copies one target and resolves shared values without changing the original', () => {
  const w = example()
  const t = node(w, w.target)!
  Object.assign(t.params, { 'training.max_epochs': 40 })
  const sibling = newBlock('train', 0, 0, {}, 'other')
  const value = newBlock('value', 0, 0, { 'training.batch_size': 3 })
  const opt = newBlock('optimizer', 0, 0, { 'training.learning_rate': 0.0003, 'training.warmup_steps': 5 })
  const warm = newBlock('warmup', 0, 0, { 'training.warmup_ratio': 0.25 })
  const points = newBlock('checkpoint', 0, 0, {
    'training.checkpoint_every_epochs': 2,
    'training.checkpoint_minutes': 1,
    'training.checkpoint_keep': 3,
  })
  w.nodes.push(sibling, value, opt, warm, points)
  w.edges.push(
    link(sibling.id, 'output', 'output'),
    link(value.id, t.id, 'value'),
    link(opt.id, t.id, 'optimizer'),
    link(warm.id, opt.id, 'warmup'),
    link(t.id, points.id, 'checkpoint'),
  )
  const raw = JSON.stringify(w)
  const copy = trialCopy(w, t.id, { steps: 3 })
  assert.notEqual(copy.id, w.id)
  assert.equal(copy.nodes.length, 8)
  assert.equal(upstream(copy).size, copy.nodes.length)
  assert.deepEqual(node(copy, t.id)?.params, { 'training.max_steps': 3, 'training.batch_size': 3 })
  assert.deepEqual(node(copy, opt.id)?.params, {
    'training.learning_rate': 0.0003,
    'training.schedule': 'constant',
  })
  assert.deepEqual(node(copy, points.id)?.params, {
    'training.checkpoint_every_epochs': 0,
    'training.checkpoint_minutes': 0,
    'training.checkpoint_keep': 3,
    'training.checkpoint_every': 0,
    'training.checkpoint_at_end': true,
  })
  assert.equal(node(copy, 'output')?.params['output.name'], 'trial-moss-study')
  assert.equal(node(copy, 'output')?.params['training.save_every'], 0)
  node(copy, 'subset')!.params['data.directory'] = '@new'
  assert.equal(JSON.stringify(w), raw)
})
test('each stage gets its own short duration, resume state requires explicit opt out', () => {
  let w = example()
  for (let n = 0; n < 2; n++) {
    const { stage, change } = appendStage(w, node(w, w.target)!)!
    stage.params = {
      'training.max_epochs': 10,
      'lora.blocks': [2, n + 3],
      'training.learning_rate': 0.001 / (n + 1),
      'training.warmup_steps': 4,
    }
    w = { ...w, ...change }
  }
  const state = newBlock('state', 0, 0, { 'training.extra_steps': 50, 'resume.state': '@old' })
  w.nodes.push(state)
  w.edges.push(link(state.id, w.target, 'initial', 'state'))
  assert.equal(trialPlan(w, w.target).stages, 2)
  assert.throws(() => trialCopy(w, w.target, { steps: 1 }), /续训/)
  const c = trialCopy(w, w.target, { steps: 1, withoutState: true })
  assert.equal(node(c, state.id), undefined)
  assert.equal(node(c, w.target)?.params['training.max_steps'], undefined)
  assert.equal(c.nodes.filter((n) => n.kind === 'checkpoint').length, 1)
  assert.deepEqual(
    modelChain(c, c.target).stages.map((n) => n.params),
    [0, 1].map((i) => ({
      'training.max_steps': 1,
      'lora.blocks': [2, i + 3],
      'training.learning_rate': 0.001 / (i + 1),
      'training.schedule': 'constant',
    })),
  )
  for (const x of [0, -1, 5, 2.5, NaN])
    assert.throws(() => trialCopy(w, w.target, { steps: x, withoutState: true }), /1 到 4/)
  assert.equal(node(w, state.id)?.params['training.extra_steps'], 50)
})
test('sampling is opt-in, limited to one final prompt and never inherits interval triggers', () => {
  const w = example()
  const first = { prompt: 'test', width: 512, height: 768 }
  const s = newBlock('sample', 0, 0, {
    'sample.enabled': false,
    'sample.steps': 16,
    'sample.at_start': true,
    'sample.every_steps': 1,
    'sample.every_epochs': 3,
  })
  const list = newBlock('prompts', 0, 0, {
    'sample.prompts': [first, 'blue'],
    'sample.seed': 51,
    'sample.negative_prompt': 'white',
  })
  w.nodes.push(s, list)
  w.edges.push(link(list.id, s.id, 'prompts'), link(w.target, s.id, 'sample'))
  const plan = trialPlan(w, w.target)
  assert.deepEqual(plan.first, first)
  assert.equal(
    trialCopy(w, w.target, { steps: 2 }).nodes.some((n) => n.kind === 'sample' || n.kind === 'prompts'),
    false,
  )
  assert.throws(() => trialCopy(w, w.target, { steps: 2, sample: { ...first, prompt: ' ' } }), /采样提示词/)
  const c = trialCopy(w, w.target, { steps: 2, sample: plan.first })
  assert.deepEqual(
    effective(
      c,
      c.nodes.find((n) => n.kind === 'sample')!,
    ),
    {
      'sample.steps': 8,
      'sample.at_end': true,
      'sample.at_start': false,
      'sample.every_steps': 0,
      'sample.every_epochs': 0,
      'sample.seed': 51,
      'sample.negative_prompt': 'white',
      'sample.prompts': [first],
    },
  )
  assert.equal(c.nodes.length, 9)
  assert.equal(s.params['sample.enabled'], false)
})

test('short training accepts all starter templates and does not drop slider conditions', () => {
  const starts = templates.filter((t) => t.start)
  assert.ok(starts.length >= 9)
  for (const template of starts) {
    const w = template.create()
    const out = w.nodes.find((n) => n.kind === 'output')!
    out.params['output.name'] = 'a'.repeat(63) + '.v1'
    const original = JSON.stringify(w)
    const c = trialCopy(w, w.target, { steps: 2 })
    assert.equal(node(c, out.id)?.params['output.name'], 'trial-' + 'a'.repeat(63))
    assert.equal(c.nodes.filter((n) => n.kind === 'train').length, 1)
    for (const n of w.nodes.filter(
      (n) => ['model', 'subset', 'adapter', 'slider'].includes(n.kind) && upstream(w).has(n.id),
    )) {
      assert.deepEqual(effective(c, node(c, n.id)!), effective(w, n))
    }
    assert.equal(JSON.stringify(w), original)
  }
})
