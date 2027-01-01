import assert from 'node:assert/strict'
import test from 'node:test'
import { effective, expandParts, exposeKernels, mergeParts, parts } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import { branchCatalog, offline, example, link, node, newBlock } from '../src/flow/graph.ts'
import { operatorIssues } from '../src/flow/operatorChecks.ts'
import { enabled, updateMode } from '../src/flow/conditional.ts'
import { fieldOwner, reviewBranch } from '../src/flow/preparation.ts'
import { height, layout, socketY } from '../src/flow/visual.ts'
import { changeModel } from '../src/flow/modelSwitch.ts'
import type { Workflow } from '../src/flow/types.ts'

test('LoRA switches preserve the shared LoKr gate control', () => {
  const params = { 'runtime.compute_mode': 'fast_int8', 'runtime.lora_forward': 'legacy' }
  assert.equal(enabled('runtime.lora_backward', params), false)
  assert.equal(enabled('runtime.ffn_gate_cache', params), true)
  assert.equal(enabled('runtime.ffn_gate_cache', { ...params, 'runtime.kernel_mode': 'legacy' }), false)
})

const specs = offline.capabilities.nodes
const runtime = {
  'runtime.compute_mode': 'fast_int8',
  'runtime.kernel_mode': 'auto',
  'runtime.kernel_profile': true,
  'runtime.lora_forward': 'auto',
  'runtime.lora_backward': 'legacy',
  'runtime.ffn_chunk_rows': 2048,
  'runtime.ffn_gate_cache': false,
  'runtime.weight_prefetch': 'overlap',
  'runtime.int8_gemm': 'fused',
  'runtime.nvfp4_backward': true,
  'runtime.attention_backend': 'flash',
}
const optimizer = {
  'training.optimizer': 'muon',
  'training.muon_batch': true,
  'training.muon_update': 'fused',
}
function splitAll() {
  let w = example()
  w.nodes.push(
    newBlock('runtime', 0, 700, { ...runtime }, 'runtime'),
    newBlock('optimizer', 0, 980, { ...optimizer }, 'optimizer'),
  )
  w.edges.push(link('runtime', 'train', 'runtime'), link('optimizer', 'train', 'optimizer'))
  w = { ...w, ...exposeKernels(w, node(w, 'runtime')!, specs) }
  for (const [host, part] of [
    ['kernels', undefined],
    ['optimizer', 'muon_kernel'],
    ['runtime', 'transfer'],
  ] as const)
    w = {
      ...w,
      ...expandParts(
        w,
        w.nodes.find((n) => n.kind === host)!,
        specs,
        part,
      ),
    }
  return w
}
const get = (w: Workflow, kind: string) => w.nodes.find((n) => n.kind === kind)!
test('all six operator nodes split once, stay upstream and merge with identical native values', () => {
  let w = splitAll()
  const sent = exchange(w, 'test')
  const placed = layout(w)
  for (const kind of ['runtime', 'optimizer']) {
    const start = get(w, kind)
    const expected = kind === 'runtime' ? runtime : optimizer
    assert.deepEqual(effective(w, start), expected)
    for (const key of Object.keys(expected)) {
      const owners = sent.nodes.filter((n) => Object.hasOwn(n.params, key))
      assert.deepEqual(
        owners.map((n) => n.id),
        [fieldOwner(w, start, key, specs).id],
      )
    }
  }
  for (const child of placed.filter((n) => specs[n.kind].module)) {
    const parent = placed.find((n) => n.kind === specs[child.kind].module!.host)!
    assert.ok(child.x < parent.x)
  }
  for (const n of placed.filter((n) => ['kernels', 'runtime', 'optimizer'].includes(n.kind))) {
    for (const folded of [false, true]) {
      const b = { ...n, folded }
      const ys = specs[n.kind].inputs.map((s, i) => socketY(b, 'in', i, s.id))
      assert.equal(new Set(ys).size, ys.length)
      assert.ok(ys.every((y) => y > 0 && y < height(b)))
    }
  }
  for (const kind of ['kernels', 'precision', 'runtime', 'optimizer'])
    w = { ...w, ...mergeParts(w, get(w, kind), specs) }
  for (const kind of ['runtime', 'optimizer']) {
    assert.equal(
      parts(w, get(w, kind)).some((p) => p.source),
      false,
    )
    assert.deepEqual(get(w, kind).params, kind === 'runtime' ? runtime : optimizer)
  }
})
test('changing mode and optimizer parks only incompatible compact fields and restores the draft', () => {
  const a = updateMode(runtime, undefined, 'runtime.compute_mode', 'fast_bf16', 'precision')
  assert.equal(a.params['runtime.int8_gemm'], undefined)
  assert.equal(a.params['runtime.nvfp4_backward'], undefined)
  assert.equal(a.params['runtime.attention_backend'], 'flash')
  const b = updateMode(a.params, a.inactive, 'runtime.kernel_mode', 'legacy', 'precision')
  assert.equal(b.params['runtime.ffn_chunk_rows'], undefined)
  assert.equal(b.params['runtime.kernel_profile'], true)
  const c = updateMode(b.params, b.inactive, 'runtime.kernel_mode', 'auto', 'precision')
  assert.deepEqual(
    updateMode(c.params, c.inactive, 'runtime.compute_mode', 'fast_int8', 'precision').params,
    runtime,
  )
  const d = updateMode(optimizer, undefined, 'training.optimizer', 'lion', 'optimizer')
  assert.deepEqual(d.params, { 'training.optimizer': 'lion' })
  assert.deepEqual(
    updateMode(d.params, d.inactive, 'training.optimizer', 'muon', 'optimizer').params,
    optimizer,
  )
  const e = updateMode(optimizer, undefined, 'training.muon_batch', false, 'muon_kernel')
  assert.equal(e.inactive['training.muon_update'], 'fused')
  assert.deepEqual(
    updateMode(e.params, e.inactive, 'training.muon_batch', true, 'muon_kernel').params,
    optimizer,
  )
})
test('implicit optimizer switches with the model, respects manual values and restores hidden parameters', () => {
  const w = example()
  const key = 'training.optimizer'
  const extras = { 'training.momentum': 0.8, 'training.muon_update': 'legacy' }
  const opt = newBlock('optimizer', 0, 0, extras, 'optimizer')
  w.nodes.push(opt)
  w.edges.push(link('optimizer', 'train', 'optimizer'))
  const fields = branchCatalog(w, opt).fields
  assert.equal(enabled('training.momentum', {}, opt.kind, fields), true)
  assert.equal(enabled('training.beta1', {}, opt.kind, fields), false)
  assert.deepEqual(operatorIssues(w, get(w, 'train'), specs), [])
  const moved = { ...w, nodes: changeModel(w, get(w, 'model'), 'anima') }
  const adam = get(moved, 'optimizer')
  assert.deepEqual(adam.params, {})
  assert.deepEqual(adam.inactive, extras)
  assert.equal(branchCatalog(moved, adam).fields[key].default, 'adamw')
  adam.params['training.beta1'] = 0.85
  const back = { ...moved, nodes: changeModel(moved, get(moved, 'model'), 'moss_image_base') }
  assert.deepEqual(get(back, 'optimizer').params, extras)
  assert.equal(get(back, 'optimizer').inactive?.['training.beta1'], 0.85)
  const manual = updateMode(extras, undefined, key, 'adamw', opt.kind, fields)
  assert.deepEqual(manual.params, { [key]: 'adamw' })
  assert.deepEqual(
    updateMode(manual.params, manual.inactive, key, undefined, opt.kind, fields).params,
    extras,
  )
  const other = { ...w, nodes: w.nodes.map((n) => (n === opt ? { ...n, params: { [key]: 'lion' } } : n)) }
  const switched = { ...other, nodes: changeModel(other, get(other, 'model'), 'krea2') }
  assert.equal(get(switched, 'optimizer').params[key], 'lion')
})

test('a shared optimizer picks the receiving model for validation and merging respects implicit Muon', () => {
  const w = example()
  const opt = newBlock('optimizer', 0, 0, {}, 'optimizer')
  const kernel = newBlock('muon_kernel', 0, 0, { 'training.muon_batch': false }, 'kernel')
  const other = newBlock('train', 0, 0, {}, 'other')
  const model = newBlock('model', 0, 0, { 'components.base_model': 'krea2' }, 'krea')
  w.nodes.push(
    opt,
    kernel,
    other,
    model,
    newBlock('adapter', 0, 0, { 'components.adapter': 'lokr' }, 'lokr'),
  )
  w.edges.push(
    link('kernel', 'optimizer', 'muon_kernel'),
    link('optimizer', 'train', 'optimizer'),
    link('optimizer', 'other', 'optimizer'),
    link('krea', 'lokr', 'base'),
    link('lokr', 'other', 'adapted'),
  )
  assert.deepEqual(operatorIssues(w, node(w, 'train')!, specs), [])
  assert.equal(operatorIssues(w, other, specs)[0].field, 'training.muon_batch')
  const merged = { ...w, ...mergeParts(w, opt, specs, 'muon_kernel') }
  assert.equal(get(merged, 'optimizer').params['training.muon_batch'], false)
})

test('a shared kernel is checked per destination and review points to the third-level provider', () => {
  const w = splitAll()
  const other = newBlock('train', 1200, 300, {}, 'other'),
    r = newBlock('runtime', 900, 300, {}, 'other_runtime')
  const p = newBlock('precision', 620, 300, {}, 'other_precision')
  const both = {
    ...w,
    nodes: [...w.nodes, other, r, p],
    edges: [
      ...w.edges,
      link(r.id, other.id, 'runtime'),
      link(p.id, r.id, 'precision'),
      link(get(w, 'kernels').id, p.id, 'kernels'),
      link('adapter', other.id, 'adapted'),
    ],
  }
  const fields = offline.catalogs['moss_image_base/lora'].fields
  const find = (branch: string) =>
    reviewBranch(both, branch, specs, () => fields)
      .flatMap((row) => row.issues.map((i) => [row.node.kind, i.field]))
      .filter(([, key]) => key?.startsWith('runtime.'))
  assert.deepEqual(find('train'), [])
  assert.deepEqual(
    find('other').sort(),
    [
      ['int8_kernel', 'runtime.int8_gemm'],
      ['int8_kernel', 'runtime.nvfp4_backward'],
      ['ffn_kernel', 'runtime.ffn_chunk_rows'],
      ['attention_kernel', 'runtime.attention_backend'],
    ].sort(),
  )
  assert.deepEqual(effective(both, get(w, 'runtime')), runtime)
})
test('MOSS custom FFN choice stays in its model draft when switching to Anima', () => {
  const w = splitAll()
  const alt = { ...w, nodes: changeModel(w, get(w, 'model'), 'anima') }
  assert.equal(get(alt, 'ffn_kernel').params['runtime.ffn_chunk_rows'], undefined)
  assert.equal(get(alt, 'int8_kernel').params['runtime.nvfp4_backward'], undefined)
  const back = { ...alt, nodes: changeModel(alt, get(alt, 'model'), 'moss_image_base') }
  assert.deepEqual(effective(back, get(back, 'runtime')), runtime)
})
