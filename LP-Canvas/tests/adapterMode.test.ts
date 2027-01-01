import test from 'node:test'
import assert from 'node:assert/strict'
import { example, link, newBlock, node, offline, readWorkflow } from '../src/flow/graph.ts'
import { exchange } from '../src/flow/documents.ts'
import { effective } from '../src/flow/modules.ts'
import {
  algorithmValue,
  algorithmView,
  changeAlgorithm,
  nextPlusRatio,
  plusChange,
  plusKey,
} from '../src/flow/adapterMode.ts'
import { basicField } from '../src/flow/simpleConfig.ts'
import { changeModel } from '../src/flow/modelSwitch.ts'
import { estimateBOFT } from '../src/flow/layers.ts'
import { selectionValues } from '../src/flow/groupValues.ts'
import type { ProjectionSchema, Workflow } from '../src/flow/types.ts'

const host = (w: Workflow) => node(w, 'adapter')!
const pick = (w: Workflow, s: string) => ({ ...w, nodes: changeAlgorithm(w, host(w), s) })
const plus = (w: Workflow, ratio = nextPlusRatio(host(w))) => ({
  ...w,
  nodes: w.nodes.map((n) => (n === host(w) ? { ...n, ...plusChange(n, ratio) } : n)),
})
const exported = (w: Workflow) => host(exchange(w, 'test')).params

test('LoRA and DoRA share projection settings and preserve LoRA+ while LoKr has its own draft', () => {
  let w = example()
  Object.assign(host(w).params, { 'lora.rank': 32, 'lora.alpha': 128, 'lora.blocks': [10, 11] })
  const original = structuredClone(w)
  w = plus(w)
  assert.equal(exported(w)[plusKey], 2)
  w = pick(plus(w, 0.75), 'dora')
  assert.equal(algorithmValue(host(w).params), 'dora')
  assert.deepEqual(exported(w), { ...host(original).params, 'lora.dora': true, [plusKey]: 0.75 })
  host(w).params['lora.dora_lr_ratio'] = 0.25
  const dora = structuredClone(w)
  const k = pick(w, 'lokr')
  assert.deepEqual(exported(k), { 'components.adapter': 'lokr' })
  Object.assign(host(k).params, { 'lokr.rank': 4 })
  const plain = pick(k, 'lora')
  assert.deepEqual(exported(plain), { ...host(original).params, [plusKey]: 0.75 })
  assert.deepEqual(exported(pick(plain, 'dora')), exported(dora))
  assert.deepEqual(exported(pick(pick(plain, 'lokr'), 'dora')), exported(dora))
  assert.deepEqual(exported(pick(plain, 'lokr')), exported(k))
  assert.deepEqual(w, dora)
})

test('LoHa and BOFT keep independent drafts, including when changing base with a parked algorithm', () => {
  const base = (w: Workflow, id: string) => ({ ...w, nodes: changeModel(w, node(w, 'model')!, id) })
  const original = plus(pick(example(), 'dora'), 2.75)
  const loha = pick(original, 'loha')
  assert.equal(selectionValues(loha, host(loha))['loha.rank'], 8)
  const h = {
    'components.adapter': 'loha',
    'loha.rank': 8,
    'loha.alpha': 16,
    'loha.targets': 'custom',
    'loha.projections': ['q', 'v'],
    'loha.blocks': [38, 40],
    'loha.block_lr': [{ start: 38, end: 40, ratio: 0.4 }],
  }
  Object.assign(host(loha).params, h)
  const boft = pick(loha, 'boft')
  const b = {
    'components.adapter': 'boft',
    'boft.block_size': 8,
    'boft.stages': 3,
    'boft.blocks': [0, 1],
    'boft.constraint': 0.1,
  }
  Object.assign(host(boft).params, b)
  assert.deepEqual(exported(boft), b)
  const anima = base(boft, 'anima')
  Object.assign(host(anima).params, { 'boft.block_size': 4, 'boft.stages': 2 })
  const other = pick(anima, 'loha')
  assert.equal(exported(other)['loha.blocks'], undefined)
  assert.equal(exported(other)['loha.block_lr'], undefined)
  const back = base(readWorkflow(JSON.stringify(other)), 'moss_image_base')
  assert.deepEqual(exported(back), h)
  assert.deepEqual(exported(pick(back, 'boft')), b)
  assert.deepEqual(exported(pick(back, 'dora')), exported(original))
  assert.deepEqual(exported(pick(base(back, 'anima'), 'boft')), {
    ...b,
    'boft.block_size': 4,
    'boft.stages': 2,
  })
})

test('BOFT count follows each projection output width and stage alignment', () => {
  const layers: ProjectionSchema = {
    depth: 2,
    targets: { all: ['q', 'v'] },
    sizes: { q: [3072, 3072], v: [3072, 24] },
  }
  assert.equal(estimateBOFT(2, ['q', 'v'], 0, 0, layers), 2 * (3072 * 8 * 3 + 24 * 8))
  assert.equal(estimateBOFT(1, ['v'], 0, 3, layers), 24 * 2 * 3)
  assert.equal(estimateBOFT(1, ['v'], 8, 2, layers), undefined)
  assert.equal(estimateBOFT(1, ['q'], 3, 0, layers), undefined)
})

test('switching LoRA+ off removes its override and re-enabling it restores an old custom ratio', () => {
  const w = example()
  Object.assign(host(w).params, { 'lora.dora': true, [plusKey]: 3.5 })
  const off = plus(w)
  assert.equal(plusKey in exported(off), false)
  assert.equal(exported(off)['lora.dora'], true)
  const restored = readWorkflow(JSON.stringify(pick(off, 'lokr')))
  assert.deepEqual(exported(plus(pick(restored, 'dora'))), exported(w))
  assert.equal(nextPlusRatio(host(plus(w, 1))), 3.5)
  assert.equal(nextPlusRatio(host(plus(w, 2))), 1)
  assert.equal(nextPlusRatio(host(plus(w, 0.5))), 1)
  assert.equal(host(exchange(off, 'test')).inactive, undefined)
})

test('the new LoRA node never sends a component key or exposes LoKr', () => {
  const w = example()
  host(w).kind = 'new_lora'
  host(w).params = { 'lora.rank': 16 }
  const f = offline.catalogs['moss_image_base/lora'].fields['lora.dora']
  const control = algorithmView(w, host(w), f, host(w).params, offline)
  assert.deepEqual(control.f.choices, ['lora', 'dora'])
  assert.equal(control.value, 'lora')
  assert.deepEqual(exported(pick(w, 'dora')), { 'lora.rank': 16, 'lora.dora': true })
  assert.equal(pick(w, 'lokr').nodes, w.nodes)
  assert.equal(f.type, 'bool')
  assert.equal(f.default, false)
})

test('shared switches are respected and no UI adapter identifier escapes to the engine', () => {
  const w = example()
  w.nodes.push(newBlock('value', -200, 0, { 'lora.dora': true }, 'source'))
  w.edges.push(link('source', 'adapter', 'value'))
  assert.equal(algorithmValue(effective(w, host(w))), 'dora')
  assert.throws(() => pick(w, 'lora'), /共享/)
  assert.throws(() => pick(w, 'lokr'), /共享/)
  assert.equal(exported(w)['components.adapter'], 'lora')
  const v = newBlock('value', 0, 0, { [plusKey]: 3 })
  const parked = { ...v, ...plusChange(v, 1) }
  assert.equal(parked.params[plusKey], 1)
  assert.equal(nextPlusRatio(parked), 3)
})

test('a shared DoRA switch temporarily suppresses a local magnitude ratio without losing the draft', () => {
  const w = example()
  Object.assign(host(w).params, { 'lora.dora': true, 'lora.dora_lr_ratio': 0.25, [plusKey]: 3 })
  const source = newBlock('value', -200, 0, { 'lora.dora': false }, 'source')
  const linked = {
    ...w,
    nodes: [...w.nodes, source],
    edges: [...w.edges, link('source', 'adapter', 'value')],
  }
  assert.equal(algorithmValue(effective(linked, host(linked))), 'lora')
  assert.equal(effective(linked, host(linked))['lora.dora_lr_ratio'], undefined)
  assert.equal(exported(linked)['lora.dora_lr_ratio'], undefined)
  assert.equal(exported(linked)[plusKey], 3)
  const on = { ...linked, nodes: [...w.nodes, { ...source, params: { 'lora.dora': true } }] }
  assert.equal(exported(on)['lora.dora_lr_ratio'], 0.25)
  assert.equal(exported(w)['lora.dora_lr_ratio'], 0.25)
})

test('the editor derives DoRA from each base model without modifying the live catalog', () => {
  for (const { base_model } of offline.capabilities.components.compatibility) {
    const w = example()
    node(w, 'model')!.params['components.base_model'] = base_model
    const f = offline.catalogs[base_model + '/lora'].fields['components.adapter']
    for (const name of ['lora', 'dora', 'lokr', 'loha', 'boft']) {
      const next = pick(w, name)
      const control = algorithmView(next, host(next), f, host(next).params, offline)
      assert.deepEqual(control.f.choices, ['lora', 'dora', 'lokr', 'loha', 'boft'])
      assert.equal(control.value, name)
      assert.notEqual(exported(next)['components.adapter'], 'dora')
    }
    assert.deepEqual(f.choices, ['lora', 'lokr', 'loha', 'boft'])
  }
  for (const key of [plusKey, 'lora.dora', 'lora.dora_lr_ratio'])
    assert.ok(
      basicField('method', host(example()), {
        key,
        allowed: true,
        modified: false,
        required: false,
        value: 1,
      }),
    )
})
