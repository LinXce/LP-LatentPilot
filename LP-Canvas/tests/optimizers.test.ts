import assert from 'node:assert/strict'
import test from 'node:test'
import { enabled, updateMode } from '../src/flow/conditional.ts'
import { exchange } from '../src/flow/documents.ts'
import { example, branchCatalog, link, newBlock, offline } from '../src/flow/graph.ts'
import { display } from '../src/flow/labels.ts'
import { layerPlan, stateSize } from '../src/flow/layerPlan.ts'
import { changeModel } from '../src/flow/modelSwitch.ts'
import { expandParts } from '../src/flow/modules.ts'
import { nodeSearch } from '../src/flow/nodeSearch.ts'
import type { Params, Value } from '../src/flow/types.ts'

const key = 'training.optimizer'
const rate = 'training.learning_rate'

function workflow(params: Params = {}) {
  const w = example()
  const optimizer = newBlock('optimizer', 0, 0, params, 'opt')
  w.nodes.push(optimizer)
  w.edges.push(link('opt', 'train', 'optimizer'))
  return w
}

test('all built-in pairs expose the same optimizer options without changing model defaults', () => {
  for (const catalog of Object.values(offline.catalogs)) {
    const field = catalog.fields[key]
    assert.deepEqual(field.choices.map(display), [
      'AdamW',
      'AdamW8bit',
      'Lion',
      'Lion8bit',
      'Muon',
      'Adafactor',
      'Prodigy',
    ])
    assert.equal(field.default, catalog.base_model.startsWith('moss_image_') ? 'muon' : 'adamw')
    assert.deepEqual(catalog.fields['training.muon_momentum_precision'].choices, ['fp32', 'int8'])
    assert.deepEqual(catalog.fields['training.muon_orthogonalization_precision'].choices, ['bf16', 'fp32'])
    assert.equal(catalog.fields['training.muon_momentum_precision'].default, 'fp32')
    assert.equal(catalog.fields['training.muon_orthogonalization_precision'].default, 'bf16')
    for (const name of [
      'muon_momentum_precision',
      'muon_orthogonalization_precision',
      'adafactor_clip_threshold',
      'prodigy_d_coef',
      'prodigy_safeguard_warmup',
      'prodigy_bias_correction',
    ]) {
      assert.equal(catalog.fields['training.' + name].owner, 'optimizer')
    }
  }
})

test('optimizer names find the node with common spelling and spacing', () => {
  const find = nodeSearch(offline)
  for (const query of ['Muon 8-bit', 'muon8bit', 'Muon INT8', 'INT8']) {
    assert.equal(find('optimizer', query), true)
    assert.equal(find('muon_kernel', query), true)
    assert.equal(find('dataset', query), false)
  }
  for (const query of ['AdamW8bit', 'adaw8bit', 'AdamW 8-bit', 'Lion_8bit', 'Adafactor', 'Prodigy']) {
    assert.equal(find('optimizer', query), true)
    assert.equal(find('dataset', query), false)
  }
})

test('conditional settings are parked locally and never sent to the wrong optimizer', () => {
  const original = { [key]: 'adamw8bit', 'training.beta1': 0.8, 'training.eps': 1e-6 }
  const first = updateMode(original, undefined, key, 'lion8bit', 'optimizer')
  assert.equal(enabled('training.eps', first.params), false)
  assert.equal(first.inactive['training.eps'], 1e-6)
  const next = updateMode(first.params, first.inactive, key, 'adafactor', 'optimizer')
  assert.equal(enabled('training.beta2', next.params), false)
  assert.equal(enabled('training.adafactor_clip_threshold', next.params), true)
  assert.equal(next.inactive['training.beta1'], 0.8)
  next.params['training.adafactor_clip_threshold'] = 1.5
  const back = updateMode(next.params, next.inactive, key, 'adamw8bit', 'optimizer')
  assert.deepEqual(back.params, original)
  assert.equal(back.inactive['training.adafactor_clip_threshold'], 1.5)
})

test('Prodigy multiplier has its own default and survives edits, model changes and reset', () => {
  let w = workflow({ [rate]: 0.00013 })
  const opt = () => w.nodes.find((n) => n.kind === 'optimizer')!
  const fields = () => branchCatalog(w, opt()).fields
  const set = (k: string, v?: Value) =>
    Object.assign(opt(), updateMode(opt().params, opt().inactive, k, v, 'optimizer', fields()))
  const model = (id: string) => {
    w = {
      ...w,
      nodes: changeModel(
        w,
        w.nodes.find((n) => n.kind === 'model')!,
        id,
      ),
    }
  }
  const before = fields()
  set(key, 'prodigy')
  assert.equal(fields()[rate].default, 1)
  assert.equal(fields()[rate].editorLabel, '学习率倍率')
  assert.equal(fields(), fields())
  assert.equal(before[rate].default, 0.0001)
  assert.equal(opt().params[rate], undefined)
  assert.equal(opt().inactive?.[rate], 0.00013)
  set(rate, 0.6)
  set('training.prodigy_d_coef', 1.5)
  const sent = exchange(w, 'test').nodes.find((n) => n.kind === 'optimizer')!
  assert.equal(sent.inactive, undefined)
  assert.equal(sent.params[rate], 0.6)
  set(key, 'adamw8bit')
  assert.equal(opt().params[rate], 0.00013)
  assert.equal(opt().params['training.prodigy_d_coef'], undefined)
  set(rate, 0.00002)
  model('anima')
  set(key, 'prodigy')
  assert.equal(opt().params[rate], 0.6)
  assert.equal(opt().params['training.prodigy_d_coef'], 1.5)
  model('moss_image_base')
  assert.equal(opt().params[rate], 0.6)
  set(key)
  assert.equal(opt().params[rate], 0.00002)
  assert.equal(fields()[key].default, 'muon')
  set(key, 'prodigy')
  set(rate)
  set(key, 'lion8bit')
  assert.equal(opt().params[rate], 0.00002)
})

test('the MOSS Rank 32 layout matches measured buffers for all seven optimizers', () => {
  const w = workflow()
  const host = w.nodes.find((n) => n.kind === 'adapter')!
  const optimizer = w.nodes.find((n) => n.kind === 'optimizer')!
  Object.assign(host.params, {
    'lora.rank': 32,
    'lora.alpha': 128,
    'lora.blocks': Array.from({ length: 32 }, (_, i) => 10 + i),
  })
  const plan = layerPlan(w, host)!
  assert.equal(plan.parameters, 56623104)
  const measured = {
    adamw: 452984832,
    adamw8bit: 115015680,
    lion: 226492416,
    lion8bit: 57507840,
    muon: 226492416,
    adafactor: 7128576,
    prodigy: 905969664,
  }
  for (const [kind, bytes] of Object.entries(measured)) {
    optimizer.params[key] = kind
    assert.deepEqual(stateSize(w, host, plan.parameters), [(plan.parameters * 8 + bytes) / 2 ** 20])
  }
  // Neither the arithmetic dtype nor splitting the Muon node alters persistent storage.
  const weightsAndGrads = 432
  optimizer.params[key] = 'muon'
  optimizer.params['training.muon_orthogonalization_precision'] = 'fp32'
  assert.deepEqual(stateSize(w, host, plan.parameters), [weightsAndGrads + 216])
  optimizer.params['training.muon_momentum_precision'] = 'int8'
  assert.deepEqual(stateSize(w, host, plan.parameters), [weightsAndGrads + 60.75])
  const split = { ...w, ...expandParts(w, optimizer, offline.capabilities.nodes, 'muon_kernel') }
  assert.deepEqual(stateSize(split, host, plan.parameters), [weightsAndGrads + 60.75])
  const child = split.nodes.find((n) => n.kind === 'muon_kernel')!
  child.params['training.muon_momentum_precision'] = 'fp32'
  assert.deepEqual(stateSize(split, host, plan.parameters), [weightsAndGrads + 216])
})

test('LoRA estimates use the 4096 element threshold, block absmax, and both Adafactor vectors', () => {
  const w = workflow()
  const host = w.nodes.find((n) => n.kind === 'adapter')!
  const optimizer = w.nodes.find((n) => n.kind === 'optimizer')!
  Object.assign(host.params, {
    'lora.targets': 'custom',
    'lora.projections': ['q'],
    'lora.blocks': [0],
    'lora.rank': 1,
  })
  const snapshot = structuredClone(offline)
  const model = snapshot.capabilities.components.base_models!.find((m) => m.id === 'moss_image_base')!
  model.projections!.sizes.q = [4095, 4097]
  assert.equal(layerPlan(w, host, snapshot)?.parameters, 8192)
  const bytes = (name: string) => {
    optimizer.params[key] = name
    return stateSize(w, host, 8192, snapshot)![0] * 2 ** 20
  }
  const base = 8192 * 8
  const compressed = 4095 * 4 + 4097 + 17 * 4
  assert.equal(bytes('adamw8bit'), base + 2 * compressed)
  assert.equal(bytes('lion8bit'), base + compressed)
  assert.equal(bytes('adafactor'), base + (8192 + 4) * 4)
  assert.equal(bytes('prodigy'), base + 8192 * 16)
  optimizer.params['training.muon_momentum_precision'] = 'int8'
  assert.equal(bytes('muon'), base + 8192 + (128 + 129) * 4)
})
