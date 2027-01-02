import { tx } from '../i18n/core.ts'
import { projectionPairs } from './methods.ts'
import { captionAllowed, captionDependents } from './captions.ts'
import { detachImages } from './datasetEdits.ts'
import { sliderMode, sliderEnabled, sliderDependents } from './slider.ts'
import type { Catalog, Params, Value } from './types.ts'
import { epochs as epochsKey, steps as stepKey } from './duration.ts'
const svdKeys = ['lora.svd_solver', 'lora.svd_slice', 'lora.svd_slice_count']
const calibration = [
  'lora.svd_drop_loud',
  'lora.calibration_samples',
  'lora.channel_mean',
  'lora.channel_stats',
]
// These knobs belong to the regular planner. Keep user overrides in the
// node's inactive draft while the engine controls low-memory placement.
export const placementKeys = [
  'runtime.activation_offload',
  'runtime.activation_cache_mib',
  'runtime.adaptive_cache',
  'runtime.adaptive_cache_policy',
  'runtime.auto_offload',
  'runtime.offload_blocks',
  'runtime.vram_budget_gib',
  'runtime.train_reserve_gib',
  'runtime.text_reserve_gib',
  'runtime.vae_tiling',
]
const mossMatrix = [
  'runtime.moss_frozen_ffn',
  'runtime.moss_gate_gradient',
  'runtime.moss_residual_fusion',
  'runtime.moss_cache_policy',
  'runtime.moss_tile_order',
]
const int8Keys = [
  ...mossMatrix,
  'runtime.int8_gemm',
  'runtime.int8_decode',
  'runtime.convrot',
  'runtime.lokr_projection',
  'runtime.nvfp4_backward',
  'runtime.moss_int8_split',
  'runtime.moss_input_fusion',
  'runtime.lora_forward',
  'runtime.lora_down',
  'runtime.lora_int8_projections',
  'runtime.lora_backward',
  'runtime.ffn_gate_cache',
]
export const muonPrecisionKeys = [
  'training.muon_momentum_precision',
  'training.muon_orthogonalization_precision',
]
export const operatorKeys = [
  'runtime.attention_backend',
  'runtime.moss_flash_varlen',
  'runtime.moss_single_attention',
  'runtime.moss_lokr_backward',
  'runtime.norm_rope',
  'runtime.fp8_decode',
  'runtime.fp8_gemm',
  'runtime.grouped_gemm',
  'runtime.nvfp4_forward',
  'runtime.lokr_mix',
  'runtime.ffn_chunk_rows',
  ...int8Keys,
]
const fast = (p: Params) =>
  p['runtime.compute_mode'] === 'fast_int8' || p['runtime.compute_mode'] === 'fast_bf16'
export function enabled(
  key: string,
  p: Params,
  kind?: string,
  fields?: Catalog['fields'],
  planned = false,
) {
  if (p['runtime.low_vram'] && placementKeys.includes(key)) return false
  // An absent switch may still be enabled by the acceleration planner.
  if (key === 'runtime.adaptive_cache_policy') return p['runtime.adaptive_cache'] !== false
  if (key === 'runtime.kernel_mode') return kind === 'kernels' || fast(p) || planned
  // A separate provider can feed several recipients with different compute modes.
  if (operatorKeys.includes(key)) {
    if (key === 'runtime.fp8_decode')
      return (
        kind === 'kernels' || kind === 'int8_kernel' || p['runtime.compute_mode'] === 'fast_bf16' || planned
      )
    if (p['runtime.kernel_mode'] === 'legacy') return false
    if (
      key === 'runtime.moss_flash_varlen' &&
      !['auto', 'flash'].includes(String(p['runtime.attention_backend'] ?? 'auto'))
    )
      return false
    if (key === 'runtime.fp8_gemm' || key === 'runtime.nvfp4_forward' || key === 'runtime.grouped_gemm')
      return (
        kind === 'kernels' || kind === 'int8_kernel' || p['runtime.compute_mode'] === 'fast_bf16' || planned
      )
    if (
      key === 'runtime.moss_single_attention' &&
      !['auto', 'efficient'].includes(String(p['runtime.attention_backend'] ?? 'auto'))
    )
      return false
    if (key === 'runtime.moss_lokr_backward' && p['runtime.lokr_mix'] === 'legacy') return false
    if (key === 'runtime.moss_gate_gradient' && p['runtime.nvfp4_backward']) return false
    if (
      key === 'runtime.moss_cache_policy' &&
      (p['runtime.ffn_gate_cache'] === false ||
        p['runtime.activation_offload'] ||
        p['runtime.activation_cache_mib'] === 0 ||
        p['training.gradient_checkpointing'] === false)
    )
      return false
    if (
      mossMatrix.includes(key) &&
      key !== 'runtime.moss_tile_order' &&
      (p['runtime.low_vram'] || p['runtime.moss_fp32_residual'] || p['runtime.moss_residual_rotation'])
    )
      return false
    if (
      (key === 'runtime.lokr_projection' || mossMatrix.includes(key)) &&
      p['runtime.int8_gemm'] === 'legacy'
    )
      return false
    // The same gate switch can also serve a downstream LoKr branch.
    if (
      ['runtime.lora_backward', 'runtime.lora_down', 'runtime.lora_int8_projections'].includes(key) &&
      p['runtime.lora_forward'] === 'legacy'
    )
      return false
    if (key === 'runtime.lora_int8_projections' && p['runtime.lora_down'] !== 'shared_int8') return false
    if (
      key === 'runtime.moss_input_fusion' &&
      kind !== 'int8_kernel' &&
      p['runtime.kernel_mode'] !== 'experimental'
    )
      return false
    if (kind === 'kernels' || kind?.endsWith('_kernel')) return true
    return int8Keys.includes(key) ? p['runtime.compute_mode'] === 'fast_int8' : fast(p) || planned
  }
  if (key === 'runtime.async_activation_offload')
    return (
      kind === 'transfer' ||
      (p['runtime.kernel_mode'] !== 'legacy' &&
        (fast(p) || planned || p['runtime.compute_mode'] == null) &&
        (!!p['runtime.low_vram'] ||
          !!p['runtime.activation_offload'] ||
          (planned && p['runtime.activation_offload'] == null)))
    )
  // Weight transfer and the optimizer live outside the precision component.
  // The compact parent may receive its compute mode via another input.
  const optimizer = p['training.optimizer'] ?? fields?.['training.optimizer']?.default
  if (key === 'training.adamw_update') return kind === 'muon_kernel' || optimizer === 'adamw'
  const muon = optimizer === 'muon'
  if (muonPrecisionKeys.includes(key)) return kind === 'muon_kernel' || muon
  if (key === 'training.muon_update')
    return (kind === 'muon_kernel' || muon) && p['training.muon_batch'] !== false
  if (key === 'training.muon_batch' && kind === 'muon_kernel') return true
  if (key === 'lora.mod_alpha') return Number(p['lora.mod_rank']) > 0
  if (key === 'lora.dora_lr_ratio') return !!p['lora.dora']
  if (key.startsWith('training.prodigy_')) return optimizer === 'prodigy'
  if (key === 'training.adafactor_clip_threshold') return optimizer === 'adafactor'
  if (['training.beta1', 'training.beta2'].includes(key)) return !muon && optimizer !== 'adafactor'
  if (
    [
      'training.momentum',
      'training.nesterov',
      'training.ns_steps',
      'training.adjust_lr_fn',
      'training.muon_batch',
    ].includes(key)
  )
    return muon
  if (key === 'training.eps') return optimizer !== 'lion' && optimizer !== 'lion8bit'
  if (svdKeys.includes(key) || calibration.includes(key)) {
    // A detached calibration can feed several LoRAs with separate initialization nodes.
    const method = p['lora.down_init']
    if (kind !== 'calibration' && method !== 'weight_svd' && method !== 'weight_svd_nodc') return false
    if (key === 'lora.channel_mean') return kind === 'calibration' || method === 'weight_svd_nodc'
    if (key === 'lora.channel_stats') return Number(p['lora.svd_drop_loud']) > 0
    return true
  }
  if (key.endsWith('.projections')) return p[key.split('.')[0] + '.targets'] === 'custom'
  if (key.startsWith('training.moss_clean_')) {
    if ((p['training.timestep'] ?? 'moss') !== 'moss') return false
    if (key === 'training.moss_clean_end') return true
    const mode = p['training.moss_clean_end'] ?? 'off'
    return key === 'training.moss_clean_window' ? mode === 'adaptive' : mode !== 'off'
  }
  if (key === 'training.huber_delta') return p['training.loss'] === 'huber'
  if (key === 'training.lr_cycles') return p['training.schedule'] === 'cosine_restarts'
  if (key === 'training.lr_power') return p['training.schedule'] === 'polynomial'
  if (key === 'training.warmup_start_ratio')
    return Number(p['training.warmup_steps']) > 0 || Number(p['training.warmup_ratio']) > 0
  if (key === 'training.warmup_steps') return !(Number(p['training.warmup_ratio']) > 0)
  if (key === stepKey) return !(Number(p[epochsKey]) > 0)
  if (key === 'training.min_lr_ratio' && p['training.schedule'] === 'dual_cosine') return false
  if (key === 'training.min_lr_ratio' || key === 'training.hold_steps')
    return !['constant', undefined].includes(p['training.schedule'] as string)
  if (key.startsWith('data.slider_')) return sliderEnabled(key, p)
  if (key === 'data.bucket_step') return p['data.buckets'] !== false
  if (key === 'data.regularization') return !p['data.validation_only']
  if (key === 'data.sampling_share') return !p['data.validation_only']
  if (key === 'data.mask_floor') return !!(p['data.alpha_mask'] || p['data.mask_directory'])
  if (key === 'data.mask_invert') return !!p['data.mask_directory']
  if (key === 'data.alpha_mask') return !p['data.mask_directory'] || !!p[key]
  if (key === 'data.mask_directory') return !p['data.alpha_mask'] || !!p[key]
  if (key.startsWith('data.')) return captionAllowed(key, p)
  if (key === 'lokr.alpha' || key === 'lokr.rank_dropout') return Number(p['lokr.rank'] ?? 16) !== 0
  return true
}
const dependents: Record<string, string[]> = {
  [sliderMode]: sliderDependents,
  'data.slider_protect': ['data.slider_protect_weight'],
  'data.caption_format': captionDependents,
  'data.buckets': ['data.bucket_step'],
  'data.validation_only': ['data.regularization', 'data.sampling_share'],
  'data.mask_directory': ['data.mask_invert', 'data.mask_floor'],
  'data.alpha_mask': ['data.mask_floor'],
  'runtime.compute_mode': ['runtime.kernel_mode', ...operatorKeys, 'runtime.async_activation_offload'],
  'runtime.kernel_mode': [...operatorKeys, 'runtime.async_activation_offload'],
  'runtime.activation_offload': ['runtime.async_activation_offload', 'runtime.moss_cache_policy'],
  'runtime.activation_cache_mib': ['runtime.moss_cache_policy'],
  'runtime.ffn_gate_cache': ['runtime.moss_cache_policy'],
  'training.gradient_checkpointing': ['runtime.moss_cache_policy'],
  'runtime.nvfp4_backward': ['runtime.moss_gate_gradient'],
  'runtime.lokr_mix': ['runtime.moss_lokr_backward'],
  'runtime.moss_fp32_residual': mossMatrix,
  'runtime.moss_residual_rotation': mossMatrix,
  'runtime.attention_backend': ['runtime.moss_flash_varlen', 'runtime.moss_single_attention'],
  'runtime.int8_gemm': ['runtime.lokr_projection', ...mossMatrix],
  'runtime.lora_forward': ['runtime.lora_down', 'runtime.lora_int8_projections', 'runtime.lora_backward'],
  'runtime.lora_down': ['runtime.lora_int8_projections'],
  'training.muon_batch': ['training.muon_update'],
  'runtime.low_vram': [...placementKeys, 'runtime.async_activation_offload', ...mossMatrix],
  'runtime.adaptive_cache': ['runtime.adaptive_cache_policy'],
  ...Object.fromEntries(projectionPairs.map(([target, projections]) => [target, [projections]])),
  'lora.down_init': [...svdKeys, ...calibration],
  'lora.svd_drop_loud': ['lora.channel_stats'],
  'lora.mod_rank': ['lora.mod_alpha'],
  'lora.dora': ['lora.dora_lr_ratio'],
  'training.optimizer': [
    'beta1',
    'beta2',
    'eps',
    'adafactor_clip_threshold',
    'prodigy_d_coef',
    'prodigy_bias_correction',
    'prodigy_safeguard_warmup',
    'muon_momentum_precision',
    'muon_orthogonalization_precision',
    'momentum',
    'nesterov',
    'ns_steps',
    'adjust_lr_fn',
    'muon_batch',
    'muon_update',
    'adamw_update',
  ].map((k) => 'training.' + k),
  'training.timestep': [
    'training.moss_clean_end',
    'training.moss_clean_min',
    'training.moss_clean_max',
    'training.moss_clean_window',
  ],
  'training.moss_clean_end': [
    'training.moss_clean_min',
    'training.moss_clean_max',
    'training.moss_clean_window',
  ],
  'training.loss': ['training.huber_delta'],
  'training.schedule': [
    'training.min_lr_ratio',
    'training.hold_steps',
    'training.lr_cycles',
    'training.lr_power',
  ],
  'training.warmup_ratio': ['training.warmup_steps', 'training.warmup_start_ratio'],
  'training.warmup_steps': ['training.warmup_start_ratio'],
  'lokr.rank': ['lokr.alpha', 'lokr.rank_dropout'],
  [epochsKey]: [stepKey],
}
// A Prodigy multiplier and an ordinary LR share a TOML key but have very
// different magnitudes. Keep the alternate value in the local draft.
const rate = 'training.learning_rate'
export function swapRates(params: Params, inactive: Params) {
  const current = params[rate]
  if (rate in inactive) params[rate] = inactive[rate]
  else delete params[rate]
  if (current !== undefined) inactive[rate] = current
  else delete inactive[rate]
}

// Only an intentional mode change parks an explicit override. Imported conflicts remain visible.
export function updateMode(
  values: Params,
  draft: Params | undefined,
  key: string,
  value?: Value,
  kind?: string,
  fields?: Catalog['fields'],
  planned = false,
) {
  const params = { ...values },
    inactive = { ...draft }
  if (key === 'data.directory' && params[key] && value !== params[key]) detachImages(params)
  if (value === undefined || value === '') delete params[key]
  else params[key] = value
  if (key !== rate || kind !== 'optimizer') delete inactive[key]
  if (key === 'training.optimizer' && kind === 'optimizer') {
    const wasMultiplier = (values[key] ?? fields?.[key]?.default) === 'prodigy'
    const multiplier = (params[key] ?? fields?.[key]?.default) === 'prodigy'
    if (wasMultiplier !== multiplier) swapRates(params, inactive)
  }
  reconcileFields(
    params,
    inactive,
    dependents[key] ?? [],
    key === 'lora.svd_drop_loud' ? 'calibration' : kind,
    fields,
    planned,
  )
  return { params, inactive }
}

// The caller owns both drafts. Process the controlling switch before its
// dependent fields, including after a model or adapter draft is restored.
export function reconcileFields(
  params: Params,
  inactive: Params,
  keys: readonly string[],
  kind?: string,
  fields?: Catalog['fields'],
  planned = false,
) {
  for (const dependent of keys) {
    const usable = enabled(dependent, params, kind, fields, planned)
    if (!usable && dependent in params) {
      inactive[dependent] = params[dependent]
      delete params[dependent]
    } else if (usable && dependent in inactive) {
      params[dependent] = inactive[dependent]
      delete inactive[dependent]
    }
  }
}

// Read current runtime requirements from the active engine, even when offline.
// Do not rewrite an explicit choice when the device or precision changes.
export function computeConflicts(catalog: Catalog, params: Params) {
  const reasons = new Map<string, string[]>()
  for (const rule of catalog.compatibility?.requirements ?? []) {
    const mode = rule.when['runtime.compute_mode']
    if (typeof mode !== 'string') continue
    const failed = Object.entries(rule.requires).some(
      ([key, value]) => (params[key] ?? catalog.fields[key]?.default) !== value,
    )
    if (failed) reasons.set(mode, [...(reasons.get(mode) ?? []), tx(rule.detail)])
  }
  return reasons
}
