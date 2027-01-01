import assert from 'node:assert/strict'
import test from 'node:test'
import { effective, expandParts, exposeKernels, mergeParts, parts } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import { offline, example, link, node, newBlock } from '../src/flow/graph.ts'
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
