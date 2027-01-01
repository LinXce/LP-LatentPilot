import test from 'node:test'
import assert from 'node:assert/strict'
import { example, newBlock, node, link, offline, readWorkflow, resetOverride } from '../src/flow/graph.ts'
import { effective, expandParts, mergeParts } from '../src/flow/modules.ts'
import { bindingIssue } from '../src/flow/valueLinks.ts'
import { exchange } from '../src/flow/documents.ts'
import { hints } from '../src/flow/hints.ts'
import { parameterSlot, unitSearch } from '../src/flow/parameterUnits.ts'
import {
  warmupChange,
  warmupKey,
  warmupValue,
  warmupSteps as steps,
  warmupRatio as ratio,
  warmupStart as start,
} from '../src/flow/warmup.ts'
import {
  intervals,
  intervalState,
  intervalChange,
  intervalEdit,
  intervalVisible,
  type IntervalMode,
} from '../src/flow/intervals.ts'
import { editorDefault, requiredParameter, defaultText, parameterValue } from '../src/flow/parameterInfo.ts'
import { assignValidation, validationGroups, splitKey, roleKey } from '../src/flow/validationMode.ts'
import { changeStart } from '../src/flow/startMode.ts'
import type { Params } from '../src/flow/types.ts'

const fields = offline.catalogs['moss_image_base/lora'].fields
const specs = offline.capabilities.nodes
test('warmup remembers both units including zero, and parks the initial LR fraction', () => {
  const n = newBlock('optimizer', 0, 0, { [steps]: 75, [start]: 0.2 })
  const choose = (key: typeof steps | typeof ratio, v = warmupValue(n, key, fields)) =>
    Object.assign(n, warmupChange(n, key, fields, v))
  choose(ratio)
  assert.equal(warmupKey(n.params), ratio)
  assert.deepEqual(n.params, { [ratio]: 0 })
  assert.deepEqual(n.inactive, { [steps]: 75, [start]: 0.2 })
  choose(ratio, 0.05)
  assert.deepEqual(n.params, { [ratio]: 0.05, [start]: 0.2 })
  choose(steps)
  assert.deepEqual(n.params, { [steps]: 75, [start]: 0.2 })
  choose(steps, 0)
  choose(ratio)
  assert.deepEqual(n.params, { [ratio]: 0.05, [start]: 0.2 })
  choose(steps)
  assert.deepEqual(n.params, { [steps]: 0 })
  assert.equal(parameterSlot(steps), parameterSlot(ratio))
  assert.ok(unitSearch(ratio, '预热步数') && unitSearch(steps, ratio))
})
test('legacy zero pairs submit one unit, ambiguous imports keep their values until resolved', () => {
  const w = example(),
    opt = newBlock('optimizer', 0, 0, { [steps]: 50, [ratio]: 0 }, 'opt')
  w.nodes.push(opt)
  const send = () => node(exchange(w, 'test'), 'opt')!.params
  assert.deepEqual(send(), { [steps]: 50 })
  opt.params[ratio] = 0.1
  assert.deepEqual(send(), { [steps]: 50, [ratio]: 0.1 })
  assert.ok(hints(w, opt, specs.optimizer, fields).some((v) => v.field === ratio))
  Object.assign(opt, warmupChange(opt, ratio, fields, 0.1))
  assert.deepEqual(send(), { [ratio]: 0.1 })
  assert.equal(warmupValue(opt, steps, fields), 50)
  const split = { ...w, ...expandParts(w, opt, specs, 'schedule') }
  const part = split.nodes.at(-1)!
  const nested = { ...split, ...expandParts(split, part, specs, 'warmup') }
  assert.equal(warmupValue(nested.nodes.at(-1)!, steps, fields), 50)
  const folded = { ...nested, ...mergeParts(nested, part, specs, 'warmup') }
  const merged = { ...folded, ...mergeParts(folded, opt, specs, 'schedule') }
  assert.deepEqual(node(merged, 'opt')!.params, opt.params)
  assert.deepEqual(node(merged, 'opt')!.inactive, opt.inactive)
})
test('a shared warmup owns both units, disabling it suppresses rather than overwrites local starting rates', () => {
  const w = example(),
    opt = newBlock('optimizer', 0, 0, { [steps]: 20, [start]: 0.1 }, 'opt')
  const shared = newBlock('value', 0, 0, { [ratio]: 0 }, 'shared')
  w.nodes.push(opt, shared)
  w.edges.push(link(shared.id, opt.id, 'value'))
  assert.deepEqual(effective(w, opt), { [ratio]: 0 })
  assert.deepEqual(node(exchange(w, 'test'), 'opt')!.params, {})
  assert.match(bindingIssue(w, newBlock('value', 0, 0, { [steps]: 1 }), opt, specs, fields) ?? '', /已接入/)
  Object.assign(shared, warmupChange(shared, steps, fields, 5))
  assert.deepEqual(effective(w, opt), { [steps]: 5, [start]: 0.1 })
  assert.deepEqual(opt.params, { [steps]: 20, [start]: 0.1 })
  assert.deepEqual(node(exchange(w, 'test'), 'shared')!.params, { [steps]: 5 })
})
for (const pair of intervals)
  test(
    pair.kind + ' schedules preserve both triggers, follow defaults, parked values and unrelated settings',
    () => {
      const { kind, steps, epochs } = pair
      const w = example()
      const n = newBlock(kind, 0, 0, { [steps]: 23, [epochs]: 5 }, 'schedule')
      w.nodes.push(n)
      const state = () => intervalState(n, fields, new Set())!
      const switchTo = (mode: IntervalMode) => Object.assign(n, intervalChange(n, state(), mode, fields))
      const transmitted = () => node(exchange(w, 'test'), n.id)!
      assert.equal(state().mode, 'both')
      assert.ok(!intervalState(n, fields, new Set([steps])))
      const oldFields = { ...fields }
      delete oldFields[epochs]
      assert.ok(!intervalState(n, oldFields, new Set()))
      switchTo('epochs')
      assert.equal(state().primary, epochs)
      assert.equal(transmitted().params[steps] ?? fields[steps].default, 0)
      assert.equal(transmitted().params[epochs], 5)
      assert.equal(transmitted().inactive, undefined)
      assert.equal(transmitted().drafts, undefined)
      const reopened = node(readWorkflow(JSON.stringify(w)), n.id)!
      assert.equal(reopened.inactive?.[steps], 23)
      assert.equal(intervalVisible(state(), steps), false)
      switchTo('steps')
      assert.equal(n.params[steps], 23)
      assert.equal(transmitted().params[epochs] ?? fields[epochs].default, 0)
      switchTo('both')
      assert.equal(n.params[steps], 23)
      assert.equal(n.params[epochs], 5)
      Object.assign(n, intervalEdit(n, state(), steps, 0))
      assert.equal(state().mode, 'both')
      switchTo('epochs')
      switchTo('both')
      assert.equal(n.params[steps], 0)
      assert.equal(n.params[epochs], 5)
    },
  )
test('opening schedules does not write defaults, and first activation seeds only missing intervals', () => {
  for (const { kind, steps, epochs } of intervals) {
    const n = newBlock(kind, 0, 0)
    const initial = structuredClone(n)
    const state = () => intervalState(n, fields, new Set())!
    assert.equal(state().mode, kind === 'checkpoint' ? 'both' : 'steps')
    assert.deepEqual(n, initial)
    Object.assign(n, intervalChange(n, state(), 'epochs', fields))
    assert.equal(n.params[epochs] ?? fields[epochs].default, kind === 'checkpoint' ? -1 : 1)
    assert.equal(n.params[steps] ?? fields[steps].default, 0)
    Object.assign(n, intervalChange(n, state(), 'both', fields))
    assert.equal(n.params[steps], kind === 'checkpoint' ? -1 : 10)
  }
  const old = newBlock('output', 0, 0, { 'training.save_every_epochs': 4 })
  assert.equal(intervalState(old, fields, new Set())?.mode, 'both')
})
test('validation changes are atomic, preserve directory roles and keep the previous split local', () => {
  const w = example(),
    g = node(w, 'dataset')!,
    v = newBlock('validation', 0, 0, { [splitKey]: 0.2 }, 'validation')
  w.nodes.push(v, newBlock('subset', 0, 0, {}, 'hold'))
  w.edges.push(link('hold', g.id, 'subset'), link(v.id, g.id, 'validation'))
  const view = validationGroups(w, v, specs)[0]
  assert.throws(() => assignValidation(w, view, ['hold', 'subset']), /训练目录/)
  const next = { ...w, ...assignValidation(w, view, ['hold']) }
  const sent = exchange(next, 'test')
  assert.equal(node(sent, 'hold')!.params[roleKey], true)
  assert.equal(node(sent, v.id)!.params[splitKey], undefined)
  assert.equal(node(next, v.id)!.inactive![splitKey], 0.2)
  assert.equal(v.params[splitKey], 0.2)
  const back = { ...next, ...assignValidation(next, validationGroups(next, g, specs)[0], []) }
  assert.equal(node(back, v.id)!.params[splitKey], 0.2)
  assert.ok(!node(back, 'hold')!.params[roleKey])
  const other = newBlock('dataset', 0, 0, {}, 'other')
  const shared = { ...w, nodes: [...w.nodes, other], edges: [...w.edges, link('hold', 'other', 'subset')] }
  assert.throws(
    () => assignValidation(shared, validationGroups(shared, v, specs)[0], ['hold']),
    /共用|共享|其他/,
  )
  assert.equal(node(shared, 'hold')!.params[roleKey], undefined)
})
test('switching a start node keeps its links and local origin paired with the correct resource only', () => {
  const w = example(),
    a = newBlock('state', 0, 0, { 'resume.state': '@runs/state' }, 'init')
  a.origin = { run_id: 'a13', asset: 'checkpoint', sha256: 'a'.repeat(64), step: 25, ema: false }
  w.nodes.push(a)
  w.edges.push(link('init', 'train', 'initial', 'state'))
  const next = { ...w, ...changeStart(w, a, 'weights', specs) }
  const sent = exchange(next, 'test')
  assert.equal(sent.edges.at(-1)!.out, 'weights')
  assert.equal(sent.edges.at(-1)!.port, 'initial')
  assert.equal(node(sent, a.id)!.drafts, undefined)
  assert.equal(node(sent, a.id)!.origin, undefined)
  assert.deepEqual(node(sent, a.id)!.params, {})
  const r = readWorkflow(JSON.stringify(next))
  const b = node(r, 'init')!
  b.params['resume.weights'] = '@runs/new.safetensors'
  const back = { ...r, ...changeStart(r, b, 'state', specs) }
  assert.deepEqual(node(back, 'init')!.origin, a.origin)
  assert.deepEqual(node(exchange(back, 'test'), 'init')!.params, a.params)
  assert.equal(back.edges.at(-1)!.out, 'state')
  assert.equal(w.edges.at(-1)!.out, 'state')
})
test('requirements track the mode, actual resource alternatives and model-specific defaults', () => {
  const required = (key: string, values: Params = {}, kind = fields[key].owner) =>
    requiredParameter(kind, key, fields[key], values)
  for (const key of [
    'data.directory',
    'output.parent',
    'model.root',
    'resume.weights',
    'resume.state',
    'sample.prompts',
  ])
    assert.ok(required(key), key)
  assert.ok(!required('model.root', { 'model.search_dirs': ['@models/moss'] }))
  assert.ok(!required('model.root', { 'model.vae': '@models/vae' }))
  for (const [key, values] of [
    ['data.fixed_caption', { 'data.caption_format': 'fixed' }],
    ['lora.projections', { 'lora.targets': 'custom' }],
    ['training.max_batch_tokens', { 'training.dynamic_batch_size': true }],
    ['runtime.ram_cache_mib', { 'runtime.prefetch_batches': 2 }],
  ] as const) {
    assert.equal(required(key), false)
    assert.equal(required(key, values), true)
  }
  const text = (key: string) =>
    defaultText(key, fields[key], resetOverride(key) ?? editorDefault(key, fields[key]))
  assert.equal(text('data.directory'), '无')
  assert.equal(text('output.export_ema'), '关闭')
  assert.equal(text('training.max_epochs'), '1 轮（首次切换）')
  assert.equal(text('training.checkpoint_every'), '-1（跟随权重）')
  assert.equal(parameterValue(ratio, fields[ratio], 0.05, '无'), '0.05（5%）')
  for (const catalog of Object.values(offline.catalogs)) {
    for (const [key, f] of Object.entries(catalog.fields)) {
      assert.ok(defaultText(key, f, resetOverride(key) ?? editorDefault(key, f)).length, key)
    }
  }
})
