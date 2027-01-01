import test from 'node:test'
import assert from 'node:assert/strict'
import {
  link,
  newBlock,
  node,
  modelKey,
  adapterKey,
  example,
  offline,
  readWorkflow,
  selection,
} from '../src/flow/graph.ts'
import type { Workflow } from '../src/flow/types.ts'
import { changeMethod, changeModel } from '../src/flow/modelSwitch.ts'
import { expandParts, mergeParts } from '../src/flow/modules.ts'
import { layerPlan } from '../src/flow/layerPlan.ts'
import { modelProfile, parseLayers } from '../src/flow/layers.ts'
import { exchange } from '../src/flow/documents.ts'
import { hints } from '../src/flow/hints.ts'
import { selectionValues } from '../src/flow/groupValues.ts'
import { templates } from '../src/flow/templates.ts'

function swap(w: Workflow, next: string) {
  return { ...w, nodes: changeModel(w, node(w, 'model')!, next) }
}
const family = (name: string) => templates.find((t) => t.title.startsWith(name))!.create()
const specs = offline.capabilities.nodes

test('kernel strategies round trip by model and stay with the precision module', () => {
  const original = family('Anima')
  const runtime = original.nodes.find((n) => n.kind === 'runtime')!
  runtime.params['runtime.kernel_mode'] = 'legacy'
  const expanded = { ...original, ...expandParts(original, runtime, specs, 'precision') }
  const k = swap(expanded, 'krea2')
  const precision = k.nodes.find((n) => n.kind === 'precision')!
  precision.params['runtime.compute_mode'] = 'fast_int8'
  precision.params['runtime.kernel_mode'] = 'experimental'
  const merged = { ...k, ...mergeParts(k, node(k, runtime.id)!, specs, 'precision') }
  const a = swap(readWorkflow(JSON.stringify(merged)), 'anima')
  assert.equal(node(a, runtime.id)!.params['runtime.kernel_mode'], 'legacy')
  assert.equal(node(a, runtime.id)!.params['runtime.compute_mode'], 'fast_bf16')
  const again = swap(a, 'krea2')
  assert.equal(node(again, runtime.id)!.params['runtime.kernel_mode'], 'experimental')
  assert.equal(node(again, runtime.id)!.params['runtime.compute_mode'], 'fast_int8')
})

test('dormant model paths and sibling fields follow a split, edit, merge and model round trip', () => {
  const original = family('Anima')
  const initial = node(original, 'model')!
  initial.params['model.transformer'] = '@anima-original'
  initial.params['model.vae'] = '@anima-vae'
  const k = swap(original, 'krea2')
  const host = node(k, 'model')!
  host.params['model.transformer'] = '@raw'
  host.params['model.vae'] = '@krea-vae'
  const expanded = { ...k, ...expandParts(k, host, specs, 'dit') }
  const a = swap(expanded, 'anima')
  const dit = a.nodes.find((n) => n.kind === 'dit')!
  assert.deepEqual(dit.params, { 'model.transformer': '@anima-original' })
  dit.params['model.transformer'] = '@anima-edited'
  const back = swap(a, 'krea2')
  const merged = { ...back, ...mergeParts(back, node(back, 'model')!, specs, 'dit') }
  assert.equal(node(merged, 'model')!.params['model.transformer'], '@raw')
  assert.equal(node(merged, 'model')!.params['model.vae'], '@krea-vae')
  const restored = swap(readWorkflow(JSON.stringify(merged)), 'anima')
  assert.equal(node(restored, 'model')!.params['model.transformer'], '@anima-edited')
  assert.equal(node(restored, 'model')!.params['model.vae'], '@anima-vae')
  assert.equal(initial.params['model.transformer'], '@anima-original')
  assert.doesNotMatch(JSON.stringify(exchange(merged, 'test')), /@anima-|drafts/)
})

test('model changes do not import a zero automatic shift into a strictly positive schedule', () => {
  const k = family('Krea')
  node(k, 'sample')!.params['sample.shift'] = 0
  node(k, 'runtime')!.params['runtime.activation_cache_mib'] = 0
  const a = swap(k, 'anima')
  assert.equal(node(a, 'sample')!.params['sample.shift'], undefined)
  node(a, 'runtime')!.params['runtime.activation_cache_mib'] = 512
  const back = swap(a, 'krea2')
  assert.equal(node(back, 'runtime')!.params['runtime.activation_cache_mib'], 0)
  assert.equal(node(back, 'sample')!.params['sample.shift'], 0)
  assert.equal(node(back, 'sample')!.params['sample.enabled'], false)
  assert.deepEqual(node(back, 'prompts')!.params, node(k, 'prompts')!.params)
})

test('family templates use real projection widths, defaults and layer counts', () => {
  const a = family('Anima')
  const k = family('Krea')
  for (const [w, model, rank, rate, count, parameters] of [
    [a, 'anima', 32, 0.00002, 224, 27525120],
    [k, 'krea2', 16, 0.0001, 140, 23396352],
  ] as const) {
    const layers = node(w, 'layers')!
    const profile = modelProfile(w, layers)!
    assert.equal(profile.depth, 28)
    assert.deepEqual(selection(w, layers), [model, 'lora'])
    assert.equal(selectionValues(w, layers)['lora.rank'], rank)
    assert.equal(offline.catalogs[model + '/lora'].fields['training.learning_rate'].default, rate)
    assert.deepEqual(layerPlan(w, node(w, 'adapter')!), { count, parameters })
    assert.equal(node(w, 'model')!.params['model.offline'], true)
    assert.throws(() => parseLayers('10-28', profile.depth))
    layers.params['lora.targets'] = 'all'
    assert.equal(layerPlan(w, node(w, 'adapter')!)?.count, model === 'anima' ? 280 : 224)
  }
  assert.deepEqual(layerPlan(a, node(a, 'adapter')!), { count: 280, parameters: 45875200 })
  assert.equal(node(k, 'runtime')!.params['runtime.base_storage'], 'int8')
  assert.equal(modelProfile(example(), example().nodes[0])?.depth, 42)
})

test('switching keeps offline settings, restores paths, targets and inactive values only in local drafts', () => {
  const m = example()
  Object.assign(node(m, 'model')!.params, { 'model.root': '@models_M', 'model.offline': true })
  const host = node(m, 'adapter')!
  Object.assign(host.params, {
    'lora.rank': 12,
    'lora.blocks': [20, 41],
    'lora.targets': 'qv',
    'lora.mod_rank': 8,
  })
  host.inactive = { 'lora.mod_alpha': 1 }
  const noise = newBlock(
    'noise',
    0,
    0,
    { 'training.timestep': 'moss', 'training.sigma_cutoff': 0.97 },
    'noise',
  )
  const dit = newBlock('dit', 0, 0, { 'model.transformer': '@moss_file' }, 'dit')
  m.nodes.push(noise, dit)
  m.edges.push(link('noise', 'train', 'noise'), link('dit', 'model', 'dit'))
  const a = swap(m, 'anima')
  const adapter = node(a, 'adapter')!
  assert.equal(node(a, 'model')!.params['model.offline'], true)
  assert.equal(node(a, 'model')!.params['model.root'], undefined)
  assert.equal(node(a, 'dit')!.params['model.transformer'], undefined)
  assert.deepEqual(node(a, 'noise')!.params, {})
  assert.equal(adapter.params['lora.rank'], 12)
  assert.equal(adapter.params['lora.mod_rank'], undefined)
  assert.equal(adapter.params['lora.targets'], 'custom')
  assert.ok(
    hints(a, adapter, specs.adapter, offline.catalogs['anima/lora'].fields).some(
      (h) => h.field === 'lora.projections',
    ),
  )
  adapter.params['lora.targets'] = 'cross_attention'
  node(a, 'model')!.params['model.root'] = '@models_A'
  const restored = swap(readWorkflow(JSON.stringify(a)), 'moss_image_base')
  assert.deepEqual(node(restored, 'adapter')!.params, host.params)
  assert.deepEqual(node(restored, 'adapter')!.inactive, host.inactive)
  assert.deepEqual(node(restored, 'dit')!.params, dit.params)
  assert.deepEqual(node(restored, 'noise')!.params, noise.params)
  assert.equal(node(restored, 'model')!.params['model.root'], '@models_M')
  const back = swap(restored, 'anima')
  assert.equal(node(back, 'adapter')!.params['lora.targets'], 'cross_attention')
  assert.equal(node(back, 'model')!.params['model.root'], '@models_A')
  assert.doesNotMatch(
    JSON.stringify(exchange(back, 'test')),
    /drafts|inactive|moss_file|models_M|lora.mod_rank/,
  )
  assert.equal(host.params['lora.targets'], 'qv')
})
test('changing adapter around a model switch keeps dormant LoRA and LoKr settings separate', () => {
  let w = example()
  function toggle(next: string) {
    const n = node(w, 'adapter')!
    w = { ...w, nodes: w.nodes.map((x) => (x.id === n.id ? { ...x, ...changeMethod(n, next) } : x)) }
    assert.equal(node(w, 'adapter')!.params[adapterKey], next)
  }
  const host = node(w, 'adapter')!
  host.params['lora.mod_rank'] = 3
  host.inactive = { 'lora.projections': ['ffn_up_gate'] }
  toggle('lokr')
  node(w, 'adapter')!.params['lokr.blocks'] = [40]
  w = swap(w, 'anima')
  assert.equal(node(w, 'adapter')!.params['lokr.blocks'], undefined)
  toggle('lora')
  assert.equal(node(w, 'adapter')!.params['lora.mod_rank'], undefined)
  w = swap(w, 'moss_image_base')
  assert.equal(node(w, 'adapter')!.params['lora.mod_rank'], 3)
  assert.deepEqual(node(w, 'adapter')!.inactive, host.inactive)
  toggle('lokr')
  assert.deepEqual(node(w, 'adapter')!.params['lokr.blocks'], [40])
})
test('detached LoRA sees its connected model and shared components are never rewritten', () => {
  const w = family('Anima')
  const extra = newBlock('model', 0, 0, { [modelKey]: 'krea2' }, 'second')
  const lone = newBlock('new_lora', 0, 0, {}, 'lone')
  const group = newBlock('layer_group', 0, 0, {}, 'group')
  const picker = newBlock('layers', 0, 0, { 'lora.targets': 'qv' }, 'detached')
  const shared = newBlock('text_encoder', 0, 0, { 'model.text_encoder': '@external' }, 'text')
  w.nodes.push(extra, lone, group, picker, shared)
  w.edges.push(
    link('second', 'lone', 'base'),
    link('group', 'lone', 'group'),
    link('detached', 'group', 'layers'),
    link('text', 'second', 'text_encoder'),
    link('text', 'model', 'text_encoder'),
  )
  assert.deepEqual(selection(w, picker), ['krea2', 'lora'])
  assert.equal(modelProfile(w, group)?.id, 'krea2')
  assert.equal(selectionValues(w, picker)['lora.rank'], 16)
  const orphan = newBlock('new_lora', 0, 0, {}, 'orphan')
  const loose = { ...w, nodes: [...w.nodes, orphan] }
  assert.deepEqual(selection(loose, orphan), ['anima', 'lora'])
  const changed = swap(w, 'moss_image_sft')
  assert.equal(node(changed, 'text'), shared)
  assert.equal(node(changed, 'detached'), picker)
  assert.equal(node(changed, 'lone'), lone)
  assert.deepEqual(selection(changed, node(changed, 'train')), ['moss_image_sft', 'lora'])
})
