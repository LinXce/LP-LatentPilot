import test from 'node:test'
import assert from 'node:assert/strict'
import { example, readWorkflow, upstream, connect, selection, offline, edgeKey } from '../src/flow/graph.ts'
import { updateMode } from '../src/flow/conditional.ts'
import { acceptsField } from '../src/flow/valueLinks.ts'
import { templates } from '../src/flow/templates.ts'
import type { Pin } from '../src/flow/types.ts'
import { bounds, fit } from '../src/flow/visual.ts'
const specs = offline.capabilities.nodes
test('the six-node foundation remains usable without a sampling branch', () => {
  const w = example()
  assert.equal(upstream(w).size, 6)
  assert.equal(w.edges.length, 5)
  assert.deepEqual(selection(w), ['moss_image_base', 'lora'])
  assert.deepEqual(readWorkflow(JSON.stringify(w)), w)
  assert.equal(Object.keys(specs).length, 57)
})
test('new output nodes start with ordinary weights only and old workflows retain implicit EMA export', () => {
  for (const template of templates) {
    for (const output of template.create().nodes.filter((n) => n.kind === 'output'))
      assert.equal(output.params['output.export_ema'], false, template.title)
  }
  const old = example()
  const output = old.nodes.find((n) => n.kind === 'output')!
  delete output.params['output.export_ema']
  old.nodes.find((n) => n.kind === 'train')!.params['training.ema_window'] = 0.1
  for (const preference of [undefined, true, false]) {
    if (preference !== undefined) output.params['output.export_ema'] = preference
    assert.deepEqual(readWorkflow(JSON.stringify(old)), old)
  }
})
test('catalog and native selection cover all sixteen supported pairs', () => {
  assert.equal(offline.capabilities.components.compatibility.length, 16)
  for (const pair of offline.capabilities.components.compatibility) {
    const catalog = offline.catalogs[pair.base_model + '/' + pair.adapter]
    const expected = pair.base_model.startsWith('moss_image_')
      ? { lora: pair.base_model === 'moss_image_base' ? 233 : 232, lokr: 217, loha: 212, boft: 211 }
      : { lora: 207, lokr: 195, loha: 193, boft: 192 }
    assert.deepEqual(catalog.fields['data.resolutions'].default, [512, 768, 1024])
    assert.equal(catalog.fields['data.bucket_step'].default, 0)
    for (const key of ['data.resolutions', 'data.bucket_step']) {
      assert.equal(catalog.fields[key].owner, 'dataset')
      assert.equal(catalog.fields[key].multiple_of, catalog.fields['data.resolution'].multiple_of)
    }
    assert.equal(catalog.fields['data.end_step'].owner, 'data_stage')
    assert.equal(catalog.fields['data.end_epoch'].owner, 'data_stage')
    assert.equal(catalog.fields['data.stages'].owner, 'protocol')
    assert.ok(catalog.fields['data.caption_format'].choices.includes('auto'))
    assert.equal(catalog.fields['sample.enabled'].owner, 'sample')
    assert.equal(catalog.fields['sample.enabled'].default, true)
    assert.equal(catalog.fields['runtime.auto_checkpoint'].owner, 'runtime')
    assert.equal(catalog.fields['runtime.auto_checkpoint'].default, false)
    assert.equal(catalog.fields['training.gradient_checkpointing'].default, true)
    const policy = catalog.fields['runtime.adaptive_cache_policy']
    assert.equal(policy.owner, 'runtime')
    assert.equal(policy.default, 'balanced')
    assert.deepEqual(policy.choices, ['balanced', 'speed', 'memory'])
    assert.equal('lora.block_ranks' in catalog.fields, pair.adapter === 'lora')
    if (pair.adapter === 'lora') {
      assert.deepEqual(catalog.fields['lora.block_ranks'].default, [])
      assert.equal(catalog.fields['lora.block_ranks'].owner, 'adapter')
    }
    const moss = pair.base_model.startsWith('moss_image_')
    assert.equal(
      'runtime.moss_int8_split' in catalog.fields,
      pair.base_model === 'moss_image_base' && pair.adapter === 'lora',
    )
    assert.equal('runtime.moss_input_fusion' in catalog.fields, moss)
    for (const key of ['runtime.lora_down', 'runtime.lora_int8_projections'])
      assert.equal(key in catalog.fields, moss && pair.adapter === 'lora')
    for (const name of ['checkpoint_minutes', 'checkpoint_keep', 'checkpoint_reserve_gib']) {
      const option = catalog.fields['training.' + name]
      assert.equal(option.owner, 'checkpoint')
      assert.equal(option.default, 0)
    }
    assert.equal(catalog.fields['training.extra_steps'].owner, 'state')
    assert.equal(catalog.fields['training.extra_steps'].default, 0)
    assert.equal(Object.keys(catalog.fields).length, expected[pair.adapter as keyof typeof expected])
    assert.equal(catalog.fields['components.adapter'].default, pair.adapter)
    assert.deepEqual(catalog.fields['runtime.base_storage'].choices, [
      'native',
      'fp16',
      'bf16',
      'int8',
      'fp8',
      'nvfp4',
      'nf4',
    ])
    assert.equal(catalog.fields['output.export_ema'].owner, 'output')
    assert.equal(catalog.fields['output.export_ema'].default, true)
    assert.equal(catalog.fields['runtime.low_vram'].owner, 'runtime')
    assert.equal(catalog.fields['runtime.low_vram'].default, false)
    assert.equal(catalog.fields['runtime.vae_encode_cpu'].owner, 'runtime')
    assert.equal(catalog.fields['runtime.vae_encode_cpu'].default, false)
    for (const f of Object.values(catalog.fields))
      assert.ok(f.owner === 'protocol' || Object.hasOwn(specs, f.owner))
  }
})
test('rewiring a single input replaces just its link and respects direction', () => {
  const w = example(),
    src = { node: 'model', id: 'base', side: 'out' } as Pin,
    dst = { node: 'adapter', id: 'base', side: 'in' } as Pin
  assert.throws(() => connect(w, src, dst, specs))
  assert.throws(() => connect(w, src, { ...dst, node: 'train', id: 'adapted' }, specs))
  w.nodes.push({ ...w.nodes[0], id: 'other' })
  const edges = connect(w, dst, { ...src, node: 'other' }, specs)
  assert.equal(edges.length, 5)
  assert.equal(new Set(edges.map(edgeKey)).size, 5)
  assert.ok(!upstream({ ...w, edges }).has('model'))
})
test('invalid and unknown workflows are handled without altering valid input', () => {
  const w = example()
  const read = () => readWorkflow(JSON.stringify(w))
  w.nodes[0].kind = 'future'
  assert.equal(read().nodes[0].kind, 'future')
  w.nodes.push(w.nodes[0])
  assert.throws(read)
  w.nodes.pop()
  w.edges[0].source = 'missing'
  assert.throws(read)
  w.edges = []
  w.format = 9
  assert.throws(read)
})
test('fit contains all cards and two endpoint margins', () => {
  const nodes = example().nodes,
    b = bounds(nodes)
  for (const width of [350, 860, 1320]) {
    const v = fit(nodes, width, 760)
    assert.ok(v.x >= 20 && v.x + b.w * v.zoom <= width - 20)
    assert.ok(v.y >= 25 && v.y + b.h * v.zoom <= 740)
  }
})

test('corrupted list drafts, duplicate links and invalid zoom never reach components', () => {
  const w = example()
  const read = () => readWorkflow(JSON.stringify(w))
  w.view = { x: 0, y: 0, zoom: 0 }
  assert.equal(read().view, undefined)
  w.view = { x: 0, y: 0, zoom: Number.MIN_VALUE }
  assert.equal(read().view, undefined)
  w.view = { x: 1e300, y: 0, zoom: 1 }
  assert.equal(read().view, undefined)
  w.view = { x: 0, y: 0, zoom: 0.14 }
  assert.deepEqual(read().view, w.view)
  w.nodes[0].params['model.search_dirs'] = 'bad'
  assert.throws(read)
  delete w.nodes[0].params['model.search_dirs']
  w.nodes[0].drafts = { moss_image_base: { 'model.search_dirs': 'bad' } }
  assert.throws(read)
  delete w.nodes[0].drafts
  w.nodes[0].inactive = { 'model.root': [123] }
  assert.throws(read)
  delete w.nodes[0].inactive
  w.nodes[1].drafts = { lokr: { 'lokr.blocks': ['bad'] } }
  assert.throws(read)
  delete w.nodes[1].drafts
  w.nodes[1].params['lora.rank'] = 4
  assert.deepEqual(read().nodes[1], w.nodes[1])
  w.edges.push(w.edges[0])
  assert.throws(read)
})

test('MOSS Muon uses complete epochs, no benchmark target or private inputs and a disabled sampler', () => {
  const w = templates.find((t) => t.title === 'MOSS-Image Base · 常规训练')!.create()
  assert.deepEqual(readWorkflow(JSON.stringify(w)), w)
  assert.equal(upstream(w).size, w.nodes.length)
  assert.deepEqual(selection(w), ['moss_image_base', 'lora'])
  const { fields } = offline.catalogs['moss_image_base/lora']
  for (const n of w.nodes)
    for (const key of Object.keys(n.params)) {
      assert.ok(acceptsField(n.kind, key, fields[key].owner, specs[n.kind]), key)
      assert.equal(fields[key].path, false, key)
    }
  const p = Object.assign({}, ...w.nodes.map((n) => n.params))
  assert.ok(!('training.optimizer' in p), 'Use the base model default until the user selects an override')
  assert.equal(p['training.learning_rate'], 0.00005)
  assert.equal(p['training.warmup_ratio'], 0.05)
  assert.equal(p['training.schedule'], 'constant')
  assert.equal(p['training.max_epochs'], 50)
  assert.equal(p['training.save_every_epochs'], 4)
  assert.equal(p['training.save_every'], 0)
  assert.equal(p['training.ema_window'], 0.1)
  assert.equal(p['output.export_ema'], false)
  assert.equal(p['data.resolution'], 1024)
  assert.equal(p['data.max_tokens'], 4096)
  assert.equal(p['lora.rank'], 32)
  assert.equal(p['lora.alpha'], 128)
  assert.equal(p['lora.targets'], 'all')
  assert.deepEqual(
    p['lora.blocks'],
    Array.from({ length: 32 }, (_, i) => i + 10),
  )
  for (const key of ['training.max_steps', 'training.warmup_steps', 'training.min_lr_ratio'])
    assert.ok(!(key in p), key)
  assert.equal(fields['training.optimizer'].default, 'muon')
  assert.equal(p['sample.enabled'], false)
  assert.equal(fields['training.warmup_ratio'].default, 0)
})

test('low VRAM switch parks placement and keeps the selected recipe and output', () => {
  const preset = templates.find((t) => t.title === 'MOSS-Image Base · 常规训练')!.create()
  const resource = preset.nodes.find((n) => n.kind === 'runtime')!
  assert.equal(resource.params['runtime.offload_blocks'], undefined)
  // A saved user minimum is parked and restored even after the starter stops setting one.
  resource.params['runtime.offload_blocks'] = 36
  const reference = structuredClone(preset)
  Object.assign(resource, updateMode(resource.params, resource.inactive, 'runtime.low_vram', true))
  assert.deepEqual(readWorkflow(JSON.stringify(preset)), preset)
  assert.equal(resource.params['runtime.low_vram'], true)
  assert.equal(resource.inactive?.['runtime.offload_blocks'], 36)
  assert.equal(resource.params['runtime.offload_blocks'], undefined)
  assert.equal(resource.params['runtime.activation_offload'], undefined)
  const restored = updateMode(resource.params, resource.inactive, 'runtime.low_vram')
  assert.deepEqual(restored.params, reference.nodes.find((n) => n.kind === 'runtime')!.params)
  assert.deepEqual(
    preset.nodes.filter((n) => n !== resource),
    reference.nodes.filter((n) => n.kind !== 'runtime'),
  )
})

test('the opt-in INT8 benchmark binds every override to its owner and leaves the sampling template intact', () => {
  const original = templates.find((t) => t.title === 'MOSS · 训练中采样')!
  const speed = templates.find((t) => t.title.endsWith('INT8 测速'))!.create()
  assert.deepEqual(readWorkflow(JSON.stringify(speed)), speed)
  assert.equal(upstream(speed).size, speed.nodes.length)
  const fields = offline.catalogs['moss_image_base/lora'].fields
  for (const n of speed.nodes)
    for (const key of Object.keys(n.params)) assert.equal(fields[key]?.owner, n.kind, key)
  const params = Object.assign({}, ...speed.nodes.map((n) => n.params))
  assert.equal(params['runtime.compute_mode'], 'fast_int8')
  assert.equal(params['runtime.offload_blocks'], 36)
  assert.equal(params['training.gradient_accumulation_steps'], 1)
  assert.deepEqual(
    params['lora.blocks'],
    Array.from({ length: 32 }, (_, i) => i + 10),
  )
  assert.ok(!speed.nodes.some((n) => n.kind === 'sample'))
  const previous = original.create()
  assert.equal(previous.nodes.find((n) => n.kind === 'runtime')!.params['runtime.compute_mode'], undefined)
  assert.ok(previous.nodes.some((n) => n.kind === 'sample'))
})
