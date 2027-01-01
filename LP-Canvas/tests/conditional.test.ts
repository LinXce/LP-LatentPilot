import { test } from 'node:test'
import assert from 'node:assert/strict'
import { enabled, updateMode } from '../src/flow/conditional.ts'
test('adaptive preferences follow the switch and survive a low-memory round trip', () => {
  const policy = 'runtime.adaptive_cache_policy'
  const key = 'runtime.adaptive_cache'
  const start = { [key]: true, [policy]: 'memory' }
  const disabled = updateMode(start, undefined, key, false, 'runtime')
  assert.deepEqual(disabled.params, { [key]: false })
  assert.deepEqual(disabled.inactive, { [policy]: 'memory' })
  const low = updateMode(disabled.params, disabled.inactive, 'runtime.low_vram', true, 'runtime')
  const normal = updateMode(low.params, low.inactive, 'runtime.low_vram', undefined, 'runtime')
  assert.deepEqual(normal, disabled)
  const following = updateMode(normal.params, normal.inactive, key, undefined, 'runtime')
  assert.deepEqual(following.params, { [policy]: 'memory' })
  assert.deepEqual(updateMode(normal.params, normal.inactive, key, true, 'runtime').params, start)
})

test('low memory mode parks manual placement until disabled or reset, leaving other user choices active', () => {
  const knobs = {
    'runtime.offload_blocks': 8,
    'runtime.activation_cache_mib': -1,
    'runtime.adaptive_cache': true,
    'runtime.adaptive_cache_policy': 'speed',
    'runtime.activation_offload': false,
    'runtime.auto_offload': true,
    'runtime.train_reserve_gib': 5.5,
    'runtime.text_reserve_gib': 2,
    'runtime.vae_tiling': false,
  }
  const retained = { 'runtime.compute_mode': 'fast_bf16', 'runtime.ram_cache_mib': 0 }
  const earlier = { 'runtime.kernel_mode': 'legacy' }
  const { params, inactive } = updateMode({ ...retained, ...knobs }, earlier, 'runtime.low_vram', true)
  assert.deepEqual(params, { ...retained, 'runtime.low_vram': true })
  assert.deepEqual(inactive, { ...earlier, ...knobs })
  for (const key of Object.keys(knobs)) assert.equal(enabled(key, params), false)
  for (const value of [false, undefined]) {
    const normal = updateMode(params, inactive, 'runtime.low_vram', value)
    assert.deepEqual(normal.params, {
      ...retained,
      ...knobs,
      ...(value === false ? { 'runtime.low_vram': false } : {}),
    })
    assert.deepEqual(normal.inactive, earlier)
  }
})

test('SVD mode changes keep inactive calibration paths local, then restore in dependency order', () => {
  const original = {
    'lora.down_init': 'weight_svd_nodc',
    'lora.channel_mean': '@test/mean.safetensors',
    'lora.channel_stats': '@test/stats.safetensors',
    'lora.svd_drop_loud': 3,
    'lora.calibration_samples': 2,
    'lora.svd_solver': 'exact',
  }
  const plain = updateMode(original, undefined, 'lora.down_init', 'kaiming')
  assert.deepEqual(plain.params, { 'lora.down_init': 'kaiming' })
  const svd = updateMode(plain.params, plain.inactive, 'lora.down_init', 'weight_svd')
  assert.equal(svd.params['lora.channel_mean'], undefined)
  assert.equal(svd.params['lora.channel_stats'], original['lora.channel_stats'])
  const off = updateMode(svd.params, svd.inactive, 'lora.svd_drop_loud', 0)
  assert.equal(off.params['lora.channel_stats'], undefined)
  const on = updateMode(off.params, off.inactive, 'lora.svd_drop_loud', 3)
  const restored = updateMode(on.params, on.inactive, 'lora.down_init', 'weight_svd_nodc')
  assert.deepEqual(restored.params, original)
  assert.equal(enabled('lora.channel_mean', {}, 'calibration'), true)
  assert.equal(enabled('lora.channel_stats', {}, 'calibration'), false)
  assert.equal(enabled('lora.channel_stats', { 'lora.svd_drop_loud': 3 }, 'calibration'), true)
})

for (const [mode, from, to, dep, value] of [
  ['training.warmup_ratio', 0, 0.05, 'training.warmup_steps', 50],
  ['training.warmup_ratio', 0.05, 0, 'training.warmup_start_ratio', 0.1],
  ['training.warmup_steps', 10, 0, 'training.warmup_start_ratio', 0.2],
  ['training.schedule', 'cosine_restarts', 'linear', 'training.lr_cycles', 3],
  ['training.schedule', 'polynomial', 'cosine', 'training.lr_power', 1.5],
  ['training.schedule', 'polynomial', 'constant', 'training.hold_steps', 4],
  ['lokr.rank', 4, 0, 'lokr.rank_dropout', 0.15],
  ['data.caption_format', 'tags', 'layout_json', 'data.prefix', 'subject, '],
  ['data.caption_format', 'tags', 'layout_json', 'data.suffix', ', scene'],
  ['data.caption_format', 'text', 'layout_json', 'data.flip', true],
  ['data.caption_format', 'tags', 'fixed', 'data.caption_extension', '.caption'],
  ['training.max_epochs', 0, 3, 'training.max_steps', 35],
  ['training.schedule', 'cosine', 'constant', 'training.min_lr_ratio', 0.2],
  ['training.loss', 'huber', 'mae', 'training.huber_delta', 0.15],
  ['data.caption_format', 'fixed', 'text', 'data.fixed_caption', 'keep me'],
  ['lokr.rank', 4, 0, 'lokr.alpha', 4],
  ['runtime.compute_mode', 'fast_int8', 'deterministic', 'runtime.kernel_mode', 'experimental'],
  ['runtime.compute_mode', 'fast_bf16', 'deterministic', 'runtime.kernel_mode', 'legacy'],
] as const) {
  test('restore explicit override for ' + mode, () => {
    const a = updateMode({ [mode]: from, [dep]: value }, {}, mode, to)
    assert.equal(enabled(dep, a.params), false)
    assert.equal(a.params[dep], undefined)
    assert.equal(a.inactive[dep], value)
    const b = updateMode(a.params, a.inactive, mode, from)
    assert.equal(b.params[dep], value)
    assert.equal(enabled(dep, b.params), true)
  })
}
