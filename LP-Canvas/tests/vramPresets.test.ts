import assert from 'node:assert/strict'
import test from 'node:test'
import { updateMode } from '../src/flow/conditional.ts'
import { exchange } from '../src/flow/documents.ts'
import { link, newBlock, node, offline, readWorkflow } from '../src/flow/graph.ts'
import { expandParts, effective } from '../src/flow/modules.ts'
import { trainingTemplate } from '../src/flow/trainingTemplates.ts'
import { applyVram, budgetKey, vramState } from '../src/flow/vramPresets.ts'
import type { Workflow } from '../src/flow/types.ts'

const create = () => trainingTemplate('moss_image_base').create()
const rt = (w: Workflow) => node(w, 'runtime')!
const train = (w: Workflow) => node(w, 'train')!
const info = (w: Workflow) => vramState(w, rt(w), offline)!
const select = (w: Workflow, choice: string) => ({ ...w, nodes: applyVram(w, rt(w), offline, choice) })
const reload = (w: Workflow) => readWorkflow(JSON.stringify(w))
const emaKey = 'training.ema_device'

test('memory tiers preserve checkpoint overrides and reject host activation with forced off', () => {
  const w = create()
  rt(w).params['training.gradient_checkpointing'] = false
  assert.equal(info(w).compactBlocked, true)
  assert.equal(select(w, 'g4').nodes, w.nodes)
  for (const tier of ['g8', 'g16', 'g24'])
    assert.equal(rt(select(w, tier)).params['training.gradient_checkpointing'], false)
})

test('switches are atomic, reversible after reload and use the latest edited values', () => {
  const start = create()
  const original = structuredClone(start)
  const low = select(start, 'g4')
  assert.deepEqual(start, original)
  assert.equal(rt(low).params['runtime.activation_cache_mib'], 0)
  assert.equal(train(low).params[emaKey], 'cpu')
  assert.equal(select(low, 'g4').nodes, low.nodes)
  assert.equal(select(low, 'unknown').nodes, low.nodes)
  // A just-blurred card may still pass its previous block object.
  const medium = { ...low, nodes: applyVram(low, rt(start), offline, 'g16') }
  assert.equal(rt(medium).params['runtime.activation_cache_mib'], -1)
  assert.equal(rt(medium).params['runtime.offload_blocks'], 0)
  assert.equal(train(medium).params[emaKey], 'device')
  assert.equal(info(medium).choice, 'g16')
  assert.deepEqual(select(reload(medium), 'restore').nodes, original.nodes)
  assert.deepEqual(select(medium, 'auto').nodes, original.nodes)

  const edited = reload(low)
  rt(edited).params[budgetKey] = 2.5
  rt(edited).drafts!.other = { 'runtime.ram_cache_mib': 99 }
  assert.equal(info(edited).choice, 'custom')
  const high = select(edited, 'g24')
  rt(high).params['runtime.ram_cache_mib'] = 512
  const restored = select(reload(high), 'restore')
  assert.equal(info(restored).choice, 'custom')
  assert.deepEqual(rt(restored).params, { ...rt(edited).params, 'runtime.ram_cache_mib': 512 })
  assert.deepEqual(rt(restored).drafts, { other: { 'runtime.ram_cache_mib': 99 } })
  assert.equal(train(restored).params[emaKey], 'cpu')
  assert.equal(info(restored).canRestore, false)
})

test('export uses only effective native fields and reopens without a preset identifier', () => {
  const fixed = select(create(), 'g8')
  const exported = reload(exchange(fixed, 'test'))
  assert.ok(exported.nodes.every((n) => !n.drafts && !n.inactive))
  assert.equal(info(exported).choice, 'g8')
  assert.equal(info(exported).canRestore, false)
  assert.equal(select(exported, 'restore').nodes, exported.nodes)
  const auto = select(exported, 'auto')
  assert.equal(info(auto).choice, 'auto')
  assert.equal(rt(auto).params[budgetKey], undefined)
  assert.equal(rt(auto).params['runtime.offload_blocks'], undefined)
  assert.equal(rt(auto).params['runtime.auto_offload'], true)
  assert.equal(rt(auto).params['runtime.compute_mode'], rt(fixed).params['runtime.compute_mode'])
  const manual = reload(exported)
  rt(manual).params['runtime.train_reserve_gib'] = 3
  assert.equal(info(manual).choice, 'custom')
  assert.deepEqual(select(select(manual, 'g16'), 'restore').nodes, manual.nodes)
})

test('CPU, low-memory mode and incomplete capabilities never partially apply a preset', () => {
  const w = select(create(), 'g16')
  const cpu = reload(w)
  rt(cpu).params['runtime.device'] = 'cpu'
  assert.match(info(cpu).blocked, /CUDA/)
  assert.equal(select(cpu, 'g8').nodes, cpu.nodes)
  const parked = reload(w)
  Object.assign(rt(parked), updateMode(rt(parked).params, undefined, 'runtime.low_vram', true))
  assert.match(info(parked).blocked, /极低显存模式/)
  assert.equal(select(parked, 'g4').nodes, parked.nodes)
  Object.assign(rt(parked), updateMode(rt(parked).params, rt(parked).inactive, 'runtime.low_vram', false))
  assert.equal(info(parked).choice, 'g16')
  const legacy = structuredClone(offline)
  legacy.capabilities.features = legacy.capabilities.features.filter((k) => k !== 'vram_budget')
  assert.equal(vramState(w, rt(w), legacy), undefined)
  assert.equal(applyVram(w, rt(w), legacy, 'g4'), w.nodes)
  legacy.capabilities.features = offline.capabilities.features
  delete legacy.catalogs['moss_image_base/lora'].fields['runtime.activation_cache_mib']
  assert.equal(vramState(w, rt(w), legacy), undefined)
  assert.equal(applyVram(w, rt(w), legacy, 'g4'), w.nodes)
})

test('split EMA updates its actual owner, with shared ports and unrelated tasks protected', () => {
  const w = create()
  const split = { ...w, ...expandParts(w, train(w), offline.capabilities.nodes, 'ema') }
  const owner = split.nodes.find((n) => n.kind === 'ema')!
  const low = select(split, 'g4')
  assert.equal(train(low).params[emaKey], 'device')
  assert.equal(node(low, owner.id)!.params[emaKey], 'cpu')
  assert.equal(effective(low, train(low))[emaKey], 'cpu')
  assert.deepEqual(select(low, 'restore').nodes, split.nodes)
  const other = newBlock('train', 0, 0, {}, 'other')
  const shared = {
    ...split,
    nodes: [...split.nodes, other],
    edges: [...split.edges, link(owner.id, other.id, 'ema')],
  }
  assert.match(info(shared).blocked, /其他分支/)
  assert.equal(select(shared, 'g4').nodes, shared.nodes)
  const together = {
    ...shared,
    edges: [...shared.edges, link('runtime', 'other', 'runtime'), link('adapter', 'other', 'adapted')],
  }
  const both = select(together, 'g8')
  assert.equal(effective(both, train(both))[emaKey], 'cpu')
  assert.equal(effective(both, other)[emaKey], 'cpu')
  assert.deepEqual(select(both, 'restore').nodes, together.nodes)
})

test('a value link or mixed-model runtime cannot be silently overridden', () => {
  const w = create()
  for (const [target, key, value] of [
    ['runtime', 'runtime.auto_offload', false],
    ['train', emaKey, 'device'],
  ] as const) {
    const src = newBlock('value', 0, 0, { [key]: value })
    const linked = { ...w, nodes: [...w.nodes, src], edges: [...w.edges, link(src.id, target, 'value')] }
    assert.match(info(linked).blocked, /共享/)
    assert.equal(select(linked, 'g8').nodes, linked.nodes)
  }
  const mixed = {
    ...w,
    nodes: [
      ...w.nodes,
      newBlock('model', 0, 0, { 'components.base_model': 'anima' }, 'model2'),
      newBlock('adapter', 0, 0, {}, 'adapter2'),
      newBlock('train', 0, 0, {}, 'train2'),
    ],
    edges: [
      ...w.edges,
      link('model2', 'adapter2', 'base'),
      link('adapter2', 'train2', 'adapted'),
      link('runtime', 'train2', 'runtime'),
    ],
  }
  assert.match(info(mixed).blocked, /不同底模/)
  assert.equal(select(mixed, 'g4').nodes, mixed.nodes)
})
