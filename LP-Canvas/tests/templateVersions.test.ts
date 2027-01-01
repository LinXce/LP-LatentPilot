import assert from 'node:assert/strict'
import test from 'node:test'
import { applyVram, vramState, tierIds } from '../src/flow/vramPresets.ts'
import { updateMode } from '../src/flow/conditional.ts'
import { node, offline, selection } from '../src/flow/graph.ts'
import { layerPlan } from '../src/flow/layerPlan.ts'
import { expandParts, mergeParts, inlineParams } from '../src/flow/modules.ts'
import { availableTemplates, templates } from '../src/flow/templates.ts'
import type { Workflow, Params } from '../src/flow/types.ts'

const models = ['moss_image_base', 'moss_image_sft', 'anima', 'krea2']
const params = (w: Workflow, id: string) => node(w, id)!.params
function defaults(w: Workflow, key: string) {
  return offline.catalogs[selection(w).join('/')].fields[key].default
}
function effective(w: Workflow) {
  const inputs: Params = Object.assign({}, ...w.nodes.map((n) => n.params))
  return (key: string) => inputs[key] ?? defaults(w, key)
}

test('quick, regular and Slider LoRA templates use the advertised base, duration and save units', () => {
  const outputs = new Set()
  for (const model of models) {
    const pair = templates.filter((t) => t.start && t.profiles?.[0] === model + '/lora')
    assert.equal(pair.length, 3)
    const [trial, regular, slider] = pair.map((t) => t.create())
    for (const w of [trial, regular, slider]) {
      assert.deepEqual(selection(w), [model, 'lora'])
      const out = params(w, 'output')
      outputs.add(out['output.name'])
      assert.equal(out['output.export_ema'], false)
      assert.equal(params(w, 'model')['model.offline'], true)
      assert.equal(effective(w)('training.optimizer'), model.startsWith('moss_') ? 'muon' : 'adamw')
    }
    assert.equal(params(slider, 'train')['training.max_steps'], 100)
    assert.equal(params(slider, 'output')['training.save_every'], 50)
    assert.equal(params(slider, 'slider')['data.slider_mode'], 'paired')
    assert.equal(params(trial, 'train')['training.max_steps'], 20)
    assert.equal(params(trial, 'train')['training.max_epochs'], undefined)
    assert.equal(params(regular, 'train')['training.max_steps'], undefined)
    const moss = model.startsWith('moss_')
    assert.equal(params(regular, 'train')['training.max_epochs'], moss ? 50 : 10)
    assert.equal(params(regular, 'output')['training.save_every'], 0)
    assert.equal(params(regular, 'output')['training.save_every_epochs'], moss ? 4 : 2)
    assert.ok(pair[0].start?.detail.includes('20 步'))
    assert.ok(pair[1].start?.detail.includes(moss ? '50 轮' : '10 轮'))
  }
  assert.equal(outputs.size, 12)
})

test('template summaries follow the connected engine without pinning the optimizer', () => {
  const id = 'moss_image_base/lora'
  const fields = offline.catalogs[id].fields
  const key = 'training.optimizer'
  const previous = { ...fields, [key]: { ...fields[key], default: 'adamw' } }
  const list = availableTemplates(offline.capabilities.features, { [id]: { fields: previous } })
  const recipes = list.filter((t) => t.start || t.summary.includes('AdamW'))
  assert.equal(recipes.length, 6)
  for (const t of recipes) {
    assert.match(t.summary, /AdamW/)
    assert.ok(t.create().nodes.every((n) => !(key in n.params)))
  }
  assert.ok(templates.some((t) => t.start?.variant === 'Base' && t.summary.includes('Muon')))
})

test('one recipe per model can use all four runtime tiers without changing its training goal', () => {
  const outputs = new Set()
  for (const model of models) {
    const family = templates.filter((t) => t.baseRecipe && t.profiles?.[0] === model + '/lora')
    assert.equal(family.length, 1)
    const recipe = family[0]
    const regular = recipe.create()
    const profiles = tierIds.map((tier) => ({
      ...regular,
      nodes: applyVram(regular, node(regular, 'runtime')!, offline, tier),
    }))
    const moss = model.startsWith('moss_')
    const usual = effective(regular)
    const plan = (w: Workflow) => layerPlan(w, node(w, 'adapter')!)!
    for (const [index, w] of profiles.entries()) {
      const get = effective(w)
      assert.equal(vramState(w, node(w, 'runtime')!, offline)?.choice, tierIds[index])
      assert.equal(w.name, regular.name)
      assert.equal(get('output.name'), usual('output.name'))
      assert.deepEqual(selection(w), [model, 'lora'])
      const rank = model === 'krea2' ? 16 : 32
      assert.equal(get('data.resolution'), 1024)
      assert.equal(get('lora.rank'), rank)
      assert.equal(get('lora.alpha'), rank * (moss ? 4 : 1))
      assert.equal(get('lora.targets'), moss ? 'all' : 'attention')
      assert.equal(get('runtime.low_vram'), false)
      assert.equal(get('runtime.vae_encode_cpu'), false)
      assert.equal(get('runtime.vram_budget_gib'), [21, 13, 6, 2.75][index])
      assert.equal(get('runtime.auto_offload'), true)
      assert.equal(get('runtime.train_reserve_gib'), [4.5, 4.5, moss ? 2.75 : 3.5, 1.625][index])
      assert.equal(get('runtime.offload_blocks'), [0, 0, moss ? 32 : 0, moss ? 42 : 28][index])
      assert.equal(get('runtime.activation_offload'), index === 3)
      const rt = node(w, 'runtime')!
      const on = updateMode(rt.params, rt.inactive, 'runtime.low_vram', true)
      assert.equal(on.params['runtime.vram_budget_gib'], undefined)
      const off = updateMode(on.params, on.inactive, 'runtime.low_vram', false)
      assert.deepEqual(off.params, { ...rt.params, 'runtime.low_vram': false })
      assert.equal(get('training.gradient_checkpointing'), true)
      assert.equal(get('runtime.device'), 'cuda')
      assert.equal(get('runtime.vae_batch_size'), 1)
      assert.equal(get('runtime.text_encoder_batch_size'), 1)
      assert.equal(get('training.batch_size'), 1)
      assert.equal(get('training.optimizer'), moss ? 'muon' : 'adamw')
      assert.ok(recipe.summary.toLowerCase().includes(String(get('training.optimizer'))))
      if (moss) assert.equal(get('training.ema_device'), index < 2 ? 'device' : 'cpu')
      for (const key of [
        'training.learning_rate',
        'training.precision',
        'training.max_steps',
        'training.max_epochs',
        'training.save_every',
        'training.save_every_epochs',
        'lora.blocks',
        'data.max_tokens',
        'runtime.base_storage',
        'runtime.compute_mode',
        'training.gradient_accumulation_steps',
      ])
        assert.deepEqual(get(key), usual(key), key)
      assert.equal(plan(w).count, plan(regular).count)
      assert.equal(plan(w).parameters, plan(regular).parameters)
      assert.ok(recipe.summary.includes('Rank ' + rank + ' / Alpha ' + get('lora.alpha')))
      assert.ok(recipe.summary.includes(String(get('data.resolution'))))
      outputs.add(get('output.name'))
    }
    const edited = structuredClone(profiles[2])
    params(edited, 'adapter')['lora.rank'] = 99
    if (moss) (params(edited, 'adapter')['lora.blocks'] as number[]).pop()
    assert.deepEqual(recipe.create().nodes, regular.nodes)
    assert.equal(params(profiles[2], 'adapter')['lora.rank'], params(regular, 'adapter')['lora.rank'])
  }
  assert.equal(outputs.size, models.length)
})

test('ultra settings remain individually editable and owned across toggles and cache node round trips', () => {
  const examples = templates.filter((p) => effective(p.create())('runtime.vae_encode_cpu'))
  assert.deepEqual(
    examples.map((t) => t.title),
    ['MOSS · 512 试训'],
  )
  for (const t of examples) {
    const w = t.create()
    const rt = node(w, 'runtime')!
    const original = structuredClone(rt)
    Object.assign(rt, updateMode(rt.params, rt.inactive, 'runtime.low_vram', false))
    assert.equal(rt.params['runtime.auto_offload'], true)
    assert.equal(rt.params['runtime.vae_encode_cpu'], true)
    assert.equal(params(w, 'dataset')['data.resolution'], 512)
    Object.assign(rt, updateMode(rt.params, rt.inactive, 'runtime.low_vram', true))
    assert.deepEqual(rt, original)
    const split = { ...w, ...expandParts(w, rt, offline.capabilities.nodes, 'cache') }
    const cache = split.nodes.find((n) => n.kind === 'cache')!
    assert.equal(cache.params['runtime.vae_encode_cpu'], true)
    assert.equal(params(split, 'runtime')['runtime.vae_encode_cpu'], true)
    assert.equal(inlineParams(split, node(split, rt.id)!)['runtime.vae_encode_cpu'], undefined)
    cache.params['runtime.vae_encode_cpu'] = false
    const merged = { ...split, ...mergeParts(split, node(split, rt.id)!, offline.capabilities.nodes) }
    assert.equal(params(merged, 'runtime')['runtime.vae_encode_cpu'], false)
    assert.equal(params(merged, 'runtime')['runtime.low_vram'], true)
  }
})

test('an SFT-only engine offers its own trials and training with no Base dependency', () => {
  const filtered = availableTemplates(offline.capabilities.features, { 'moss_image_sft/lora': {} })
  assert.deepEqual(
    filtered.map((t) => t.title),
    [
      'MOSS-Image SFT · 快速试训',
      'MOSS-Image SFT · 常规训练',
      'MOSS-Image SFT · Slider LoRA',
      '数据处理与预览',
    ],
  )
})
