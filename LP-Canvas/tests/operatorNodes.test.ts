import assert from 'node:assert/strict'
import test from 'node:test'
import { effective, expandParts, exposeKernels, mergeParts, parts } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import { branchCatalog, offline, example, link, node, newBlock } from '../src/flow/graph.ts'
import { operatorIssues } from '../src/flow/operatorChecks.ts'
import { enabled, updateMode } from '../src/flow/conditional.ts'
import { fieldOwner, reviewBranch } from '../src/flow/preparation.ts'
import { height, layout, socketY } from '../src/flow/visual.ts'
import { changeAdapter, changeModel, updateOptimizerPart } from '../src/flow/modelSwitch.ts'
import { operatorFilter, optimizerFor } from '../src/flow/operatorContext.ts'
import type { Workflow } from '../src/flow/types.ts'

test('LoRA switches preserve the shared LoKr gate control', () => {
  const params = { 'runtime.compute_mode': 'fast_int8', 'runtime.lora_forward': 'legacy' }
  assert.equal(enabled('runtime.lora_backward', params), false)
  assert.equal(enabled('runtime.ffn_gate_cache', params), true)
  assert.equal(enabled('runtime.ffn_gate_cache', { ...params, 'runtime.kernel_mode': 'legacy' }), false)
})

const specs = offline.capabilities.nodes
for (const key of ['runtime.fp8_gemm', 'runtime.grouped_gemm'])
  test(key + ' is opt-in, visible in BF16 and checked at every receiving task', () => {
    const params = { 'runtime.compute_mode': 'fast_bf16', [key]: 'forward' }
    assert.equal(enabled(key, params), true)
    assert.equal(enabled(key, { ...params, 'runtime.kernel_mode': 'legacy' }), false)
    assert.equal(enabled(key, { 'runtime.compute_mode': 'fast_int8' }), false)
    assert.equal(enabled(key, {}, 'int8_kernel'), true)
    const w = example()
    const r = newBlock('runtime', 0, 700, params, 'runtime')
    w.nodes.push(r)
    w.edges.push(link('runtime', 'train', 'runtime'))
    const issues = () => operatorIssues(w, node(w, 'train')!, specs).filter((x) => x.field === key)
    assert.equal(issues().length, 0)
    r.params['runtime.compute_mode'] = 'fast_int8'
    assert.equal(issues().length, 1)
    r.params[key] = 'off'
    assert.equal(issues().length, 0)
  })

test('compensated NVFP4 forward is independent of INT8 gradient conversion', () => {
  const key = 'runtime.nvfp4_forward'
  const params = { 'runtime.compute_mode': 'fast_bf16', [key]: true }
  assert.equal(enabled(key, params), true)
  assert.equal(enabled(key, { ...params, 'runtime.kernel_mode': 'legacy' }), false)
  assert.equal(enabled(key, { 'runtime.compute_mode': 'fast_int8' }), false)
  assert.equal(enabled(key, {}, 'int8_kernel'), true)
  const w = example()
  const r = newBlock('runtime', 0, 700, params, 'runtime')
  w.nodes.push(r)
  w.edges.push(link('runtime', 'train', 'runtime'))
  const issues = () => operatorIssues(w, node(w, 'train')!, specs).filter((x) => x.field === key)
  assert.equal(issues().length, 0)
  r.params['runtime.compute_mode'] = 'fast_int8'
  assert.equal(issues().length, 1)
  r.params[key] = false
  assert.equal(issues().length, 0)
})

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
  'runtime.norm_rope': 'legacy',
}
const optimizer = {
  'training.optimizer': 'muon',
  'training.muon_momentum_precision': 'int8',
  'training.muon_orthogonalization_precision': 'fp32',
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
const method = (w: Workflow, next: string) => ({ ...w, nodes: changeAdapter(w, get(w, 'adapter'), next) })
const model = (w: Workflow, next: string) => ({ ...w, nodes: changeModel(w, get(w, 'model'), next) })

test('MOSS-only acceleration survives disassembly and adapter changes but stays off other families', () => {
  let w = splitAll()
  const controls = [
    ['attention_kernel', 'runtime.moss_flash_varlen'],
    ['transfer', 'runtime.async_activation_offload'],
    ['norm_kernel', 'runtime.moss_residual_rotation'],
  ] as const
  const fields = branchCatalog(w, get(w, 'train')).fields
  assert.equal(fields['training.moss_clean_end'].default, 'off')
  assert.equal(fields['training.moss_loss_by_noise'].default, false)
  assert.equal(fields['training.moss_residual_interval'].default, 0)
  assert.equal(fields['runtime.moss_fp32_residual'].default, false)
  for (const [kind, key] of controls) {
    assert.equal(fields[key].default, false)
    get(w, kind).params[key] = true
  }
  get(w, 'train').params['training.moss_clean_end'] = 'adaptive'
  get(w, 'train').inactive = { 'training.moss_clean_window': 128 }
  const read = () => effective(w, get(w, 'runtime'))
  for (const [, key] of controls) assert.equal(read()[key], true)
  w = method(w, 'lokr')
  for (const [, key] of controls) assert.equal(read()[key], true)
  w = model(w, 'anima')
  for (const [, key] of controls) assert.equal(read()[key], undefined)
  assert.equal(get(w, 'train').params['training.moss_clean_end'], undefined)
  assert.equal(get(w, 'train').inactive?.['training.moss_clean_window'], undefined)
  w = model(w, 'moss_image_base')
  assert.equal(get(w, 'train').params['training.moss_clean_end'], 'adaptive')
  assert.equal(get(w, 'train').inactive?.['training.moss_clean_window'], 128)
  for (const [, key] of controls) assert.equal(read()[key], true)
  w = { ...w, ...mergeParts(w, get(w, 'kernels'), specs) }
  for (const [, key] of controls) assert.equal(read()[key], true)
})

test('projection options follow LoRA and LoKr without leaking into LoHa or BOFT', () => {
  let w = splitAll()
  const ffn = 'runtime.moss_cache_policy'
  const grad = 'runtime.moss_gate_gradient'
  const factor = 'runtime.moss_lokr_backward'
  const read = () => effective(w, get(w, 'runtime'))
  const fields = () => branchCatalog(w, get(w, 'train')).fields
  assert.equal(fields()[ffn].default, 'legacy')
  assert.equal(fields()[grad].default, false)
  assert.equal(fields()[factor], undefined)
  get(w, 'int8_kernel').params['runtime.nvfp4_backward'] = false
  get(w, 'ffn_kernel').params = { 'runtime.ffn_gate_cache': true, [ffn]: 'qkv', [grad]: true }
  w = method(w, 'lokr')
  assert.equal(read()[ffn], 'qkv')
  assert.equal(fields()[factor].default, false)
  get(w, 'lora_kernel').params[factor] = true
  for (const id of ['loha', 'boft']) {
    w = method(w, id)
    for (const field of [ffn, grad, factor]) {
      assert.equal(fields()[field], undefined)
      assert.equal(read()[field], undefined)
    }
  }
  w = method(w, 'lora')
  assert.equal(read()[ffn], 'qkv')
  assert.equal(read()[grad], true)
  assert.equal(read()[factor], undefined)
  w = method(w, 'lokr')
  assert.equal(read()[factor], true)
})

test('dual cosine and its hold stay together in the MOSS draft', () => {
  let w = splitAll()
  const schedule = 'training.schedule'
  const hold = 'training.hold_steps'
  const read = () => get(w, 'optimizer').params
  Object.assign(read(), { [schedule]: 'dual_cosine', [hold]: 3 })
  w = model(w, 'anima')
  assert.equal(read()[schedule], undefined)
  assert.equal(read()[hold], undefined)
  w = model(w, 'moss_image_base')
  assert.equal(read()[schedule], 'dual_cosine')
  assert.equal(read()[hold], 3)
})

test('LoRA and LoKr overrides belong to the current adapter and base, including nested and merged parts', () => {
  const original = splitAll()
  Object.assign(get(original, 'lora_kernel').params, {
    'runtime.lora_down': 'shared_int8',
    'runtime.lora_int8_projections': ['q', 'v'],
  })
  const before = structuredClone(effective(original, get(original, 'runtime')))
  let w = method(original, 'lokr')
  const lo = get(w, 'lora_kernel')
  const relevant = operatorFilter(w, lo, branchCatalog(w, lo).fields)
  assert.equal(relevant('runtime.lora_down'), false)
  assert.equal(relevant('runtime.lokr_projection'), true)
  assert.equal(relevant('runtime.ffn_chunk_rows'), false)
  assert.deepEqual(lo.params, {})
  assert.deepEqual(get(w, 'ffn_kernel').params, { 'runtime.ffn_gate_cache': false })
  assert.equal(
    exchange(w, 'test').nodes.some((n) => 'runtime.lora_backward' in n.params),
    false,
  )
  lo.params['runtime.lokr_mix'] = 'legacy'
  w = model(w, 'anima')
  assert.equal(get(w, 'lora_kernel').params['runtime.lokr_mix'], undefined)
  w = method(w, 'lora')
  assert.equal(get(w, 'lora_kernel').params['runtime.lora_down'], undefined)
  w = model(w, 'moss_image_base')
  assert.deepEqual(effective(w, get(w, 'runtime')), before)
  w = { ...w, ...mergeParts(w, get(w, 'kernels'), specs) }
  w = method(w, 'lokr')
  const r = effective(w, get(w, 'runtime'))
  assert.equal(r['runtime.lokr_mix'], 'legacy')
  assert.equal(r['runtime.ffn_chunk_rows'], undefined)
  assert.equal(r['runtime.lora_down'], undefined)
  w = method(w, 'lora')
  assert.deepEqual(effective(w, get(w, 'runtime')), before)
  assert.deepEqual(effective(original, get(original, 'runtime')), before)
})

test('switching precision while another adapter is selected reconciles active and parked operators', () => {
  const source = example()
  const key = 'runtime.lora_down'
  const scope = 'runtime.lora_int8_projections'
  const mode = 'runtime.compute_mode'
  source.nodes.push(
    newBlock(
      'runtime',
      0,
      0,
      {
        [mode]: 'fast_int8',
        [key]: 'shared_int8',
        [scope]: ['q', 'v'],
      },
      'runtime',
    ),
  )
  source.edges.push(link('runtime', 'train', 'runtime'))
  const selectMode = (flow: Workflow, value?: string) => {
    const r = get(flow, 'runtime')
    const settings = updateMode(r.params, r.inactive, mode, value, 'runtime')
    return { ...flow, nodes: flow.nodes.map((n) => (n.id === r.id ? { ...n, ...settings } : n)) }
  }
  for (const selected of ['fast_bf16', 'deterministic', undefined]) {
    let w = method(source, 'lokr')
    w = method(selectMode(w, selected), 'lora')
    assert.equal(get(w, 'runtime').params[key], undefined)
    assert.equal(get(w, 'runtime').inactive?.[key], 'shared_int8')
    assert.deepEqual(get(w, 'runtime').inactive?.[scope], ['q', 'v'])
    w = method(selectMode(method(w, 'lokr'), 'fast_int8'), 'lora')
    assert.equal(get(w, 'runtime').params[key], 'shared_int8')
    assert.deepEqual(get(w, 'runtime').params[scope], ['q', 'v'])
    assert.equal(get(w, 'runtime').inactive?.[scope], undefined)
  }
})

test('changing a branch does not rewrite a shared operator', () => {
  const w = splitAll()
  const lo = get(w, 'lora_kernel')
  const r = newBlock('runtime', 0, 0, {}, 'sibling')
  const t = newBlock('train', 0, 0, {}, 'other')
  const shared = {
    ...w,
    nodes: [...w.nodes, r, t],
    edges: [...w.edges, link(r.id, t.id, 'runtime'), link(lo.id, r.id, 'lora_kernel')],
  }
  const changed = method(shared, 'lokr')
  assert.equal(get(changed, 'lora_kernel'), lo)
  assert.equal(get(changed, 'ffn_kernel').params['runtime.ffn_chunk_rows'], undefined)
})

test('optimizer component follows the connected optimizer without overwriting the other family', () => {
  let w = splitAll()
  const update = (name: string) => {
    const owner = get(w, 'optimizer')
    const params = { 'training.optimizer': name }
    const child = updateOptimizerPart(w, owner, params, branchCatalog(w, owner).fields)!
    w = {
      ...w,
      nodes: w.nodes.map((n) => (n.id === owner.id ? { ...n, params } : n.id === child.id ? child : n)),
    }
    const fields = branchCatalog(w, child).fields
    assert.equal(optimizerFor(w, child, fields), name)
    const show = operatorFilter(w, child, fields)
    assert.equal(show('training.muon_update'), name === 'muon')
    assert.equal(show('training.adamw_update'), name === 'adamw')
    return child
  }
  const initial = structuredClone(get(w, 'muon_kernel').params)
  const adam = update('adamw')
  assert.deepEqual(adam.params, {})
  adam.params['training.adamw_update'] = 'legacy'
  assert.deepEqual(update('adamw8bit').params, {})
  assert.deepEqual(update('muon').params, initial)
  assert.deepEqual(update('adamw').params, { 'training.adamw_update': 'legacy' })
})

test('high-value channel splitting follows Base LoRA through inline and detached precision controls', () => {
  const key = 'runtime.moss_int8_split'
  const w = splitAll()
  const node = get(w, 'int8_kernel')
  assert.equal(offline.catalogs['moss_image_base/lora'].fields[key].default, false)
  assert.equal(enabled(key, { 'runtime.compute_mode': 'fast_bf16' }, 'runtime'), false)
  assert.equal(enabled(key, { 'runtime.compute_mode': 'fast_int8' }, 'runtime'), true)
  node.params[key] = true
  assert.deepEqual(operatorIssues(w, get(w, 'train'), specs), [])
  assert.equal(effective(w, get(w, 'runtime'), specs)[key], true)
  assert.equal(get(exchange(w, 'test'), 'int8_kernel').params[key], true)
  const sft = model(w, 'moss_image_sft')
  assert.equal(get(sft, 'int8_kernel').params[key], undefined)
  assert.equal(get(model(sft, 'moss_image_base'), 'int8_kernel').params[key], true)
  const lokr = method(w, 'lokr')
  assert.equal(get(lokr, 'int8_kernel').params[key], undefined)
  assert.equal(get(method(lokr, 'lora'), 'int8_kernel').params[key], true)
  get(w, 'adapter').params['lora.dora'] = true
  assert.ok(operatorIssues(w, get(w, 'train'), specs).some((i) => i.field === key))
})

test('MOSS input and LoRA down projection choices survive operator splits and mode changes', () => {
  const w = splitAll()
  const lo = get(w, 'lora_kernel')
  const down = 'runtime.lora_down'
  const selected = 'runtime.lora_int8_projections'
  const fusion = 'runtime.moss_input_fusion'
  const forward = 'runtime.lora_forward'
  get(w, 'kernels').params['runtime.kernel_mode'] = 'experimental'
  get(w, 'int8_kernel').params[fusion] = true
  lo.params[down] = 'shared_int8'
  lo.params[selected] = ['q', 'v']
  assert.deepEqual(operatorIssues(w, get(w, 'train'), specs), [])
  const values = effective(w, get(w, 'runtime'), specs)
  assert.equal(values[fusion], true)
  assert.deepEqual(values[selected], ['q', 'v'])
  assert.deepEqual(get(exchange(w, 'test'), 'lora_kernel').params[selected], ['q', 'v'])
  for (const [key, mode, restore] of [
    [down, 'packed_qkv', 'shared_int8'],
    [forward, 'legacy', 'auto'],
  ] as const) {
    const off = updateMode(lo.params, undefined, key, mode, lo.kind)
    assert.equal(off.params[selected], undefined)
    assert.equal(enabled(selected, off.params, lo.kind), false)
    const on = updateMode(off.params, off.inactive, key, restore, lo.kind)
    assert.deepEqual(on.params, lo.params)
  }
  get(w, 'kernels').params['runtime.kernel_mode'] = 'auto'
  assert.deepEqual(
    operatorIssues(w, get(w, 'train'), specs).map((i) => i.field),
    [fusion],
  )
})

test('all seven operator nodes split once, stay upstream and merge with identical native values', () => {
  let w = splitAll()
  for (const kind of [
    'lora_kernel',
    'int8_kernel',
    'attention_kernel',
    'ffn_kernel',
    'transfer',
    'norm_kernel',
    'muon_kernel',
  ]) {
    assert.equal(w.nodes.filter((n) => n.kind === kind).length, 1, kind)
  }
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
  for (const k of ['training.muon_momentum_precision', 'training.muon_orthogonalization_precision']) {
    assert.equal(enabled(k, e.params, 'muon_kernel'), true)
    assert.equal(enabled(k, { 'training.optimizer': 'adamw' }, 'optimizer'), false)
    assert.ok(k in e.params)
  }
  assert.deepEqual(
    updateMode(e.params, e.inactive, 'training.muon_batch', true, 'muon_kernel').params,
    optimizer,
  )
})
test('implicit optimizer switches with the model, respects manual values and restores hidden parameters', () => {
  const w = example()
  const key = 'training.optimizer'
  const extras = {
    'training.momentum': 0.8,
    'training.muon_update': 'legacy',
    'training.muon_momentum_precision': 'int8',
    'training.muon_orthogonalization_precision': 'fp32',
  }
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
  for (const [k, v] of [
    ['training.muon_momentum_precision', 'int8'],
    ['training.muon_orthogonalization_precision', 'fp32'],
  ]) {
    kernel.params = { [k]: v }
    assert.equal(operatorIssues(w, other, specs)[0].field, k)
    assert.deepEqual(operatorIssues(w, get(w, 'train'), specs), [])
  }
  kernel.params = { 'training.muon_batch': false }
  const merged = { ...w, ...mergeParts(w, opt, specs, 'muon_kernel') }
  assert.equal(get(merged, 'optimizer').params['training.muon_batch'], false)
})

test('a shared kernel is checked per destination and review points to the third-level provider', () => {
  const w = splitAll()
  const other = newBlock('train', 1200, 300, {}, 'other'),
    r = newBlock('runtime', 900, 300, {}, 'other_runtime')
  const p = newBlock('precision', 620, 300, { 'runtime.compute_mode': 'deterministic' }, 'other_precision')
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
