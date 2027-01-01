import { captionAllowed, captionDependents } from './captions.ts'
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
  'runtime.auto_offload',
  'runtime.offload_blocks',
  'runtime.vram_budget_gib',
  'runtime.train_reserve_gib',
  'runtime.text_reserve_gib',
  'runtime.vae_tiling',
]
const int8Keys = [
  'runtime.int8_gemm',
  'runtime.nvfp4_backward',
  'runtime.lora_forward',
  'runtime.lora_backward',
  'runtime.ffn_gate_cache',
]
export const operatorKeys = ['runtime.attention_backend', 'runtime.ffn_chunk_rows', ...int8Keys]
const fast = (p: Params) =>
  p['runtime.compute_mode'] === 'fast_int8' || p['runtime.compute_mode'] === 'fast_bf16'
export function enabled(key: string, p: Params, kind?: string, fields?: Catalog['fields']) {
  if (p['runtime.low_vram'] && placementKeys.includes(key)) return false
  if (key === 'runtime.kernel_mode') return kind === 'kernels' || fast(p)
  // A separate provider can feed several recipients with different compute modes.
  if (operatorKeys.includes(key)) {
    if (p['runtime.kernel_mode'] === 'legacy') return false
    // The same gate switch can also serve a downstream LoKr branch.
    if (key === 'runtime.lora_backward' && p['runtime.lora_forward'] === 'legacy') return false
    if (kind === 'kernels' || kind?.endsWith('_kernel')) return true
    return int8Keys.includes(key) ? p['runtime.compute_mode'] === 'fast_int8' : fast(p)
  }
  // Weight transfer and the optimizer live outside the precision component.
  // The compact parent may receive its compute mode via another input.
  const optimizer = p['training.optimizer'] ?? fields?.['training.optimizer']?.default
  const muon = optimizer === 'muon'
  if (key === 'training.muon_update')
    return (kind === 'muon_kernel' || muon) && p['training.muon_batch'] !== false
  if (key === 'training.muon_batch' && kind === 'muon_kernel') return true
  if (key === 'lora.mod_alpha') return Number(p['lora.mod_rank']) > 0
  if (['training.beta1', 'training.beta2'].includes(key)) return !muon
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
  if (key === 'training.eps') return optimizer !== 'lion'
  if (svdKeys.includes(key) || calibration.includes(key)) {
    // A detached calibration can feed several LoRAs with separate initialization nodes.
    const method = p['lora.down_init']
    if (kind !== 'calibration' && method !== 'weight_svd' && method !== 'weight_svd_nodc') return false
    if (key === 'lora.channel_mean') return kind === 'calibration' || method === 'weight_svd_nodc'
    if (key === 'lora.channel_stats') return Number(p['lora.svd_drop_loud']) > 0
    return true
  }
  if (key.endsWith('.projections')) return p[key.split('.')[0] + '.targets'] === 'custom'
  if (key === 'training.huber_delta') return p['training.loss'] === 'huber'
  if (key === 'training.lr_cycles') return p['training.schedule'] === 'cosine_restarts'
  if (key === 'training.lr_power') return p['training.schedule'] === 'polynomial'
  if (key === 'training.warmup_start_ratio')
    return Number(p['training.warmup_steps']) > 0 || Number(p['training.warmup_ratio']) > 0
  if (key === 'training.warmup_steps') return !(Number(p['training.warmup_ratio']) > 0)
  if (key === stepKey) return !(Number(p[epochsKey]) > 0)
  if (key === 'training.min_lr_ratio' || key === 'training.hold_steps')
    return !['constant', undefined].includes(p['training.schedule'] as string)
  if (key.startsWith('data.')) return captionAllowed(key, p)
  if (key === 'lokr.alpha' || key === 'lokr.rank_dropout') return Number(p['lokr.rank'] ?? 16) !== 0
  return true
}
const dependents: Record<string, string[]> = {
  'data.caption_format': captionDependents,
  'runtime.compute_mode': ['runtime.kernel_mode', ...operatorKeys],
  'runtime.kernel_mode': operatorKeys,
  'runtime.lora_forward': ['runtime.lora_backward'],
  'training.muon_batch': ['training.muon_update'],
  'runtime.low_vram': placementKeys,
  'lora.targets': ['lora.projections'],
  'lokr.targets': ['lokr.projections'],
  'lora.down_init': [...svdKeys, ...calibration],
  'lora.svd_drop_loud': ['lora.channel_stats'],
  'lora.mod_rank': ['lora.mod_alpha'],
  'training.optimizer': [
    'beta1',
    'beta2',
    'eps',
    'momentum',
    'nesterov',
    'ns_steps',
    'adjust_lr_fn',
    'muon_batch',
    'muon_update',
  ].map((k) => 'training.' + k),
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
// Only an intentional mode change parks an explicit override. Imported conflicts remain visible.
export function updateMode(
  values: Params,
  draft: Params | undefined,
  key: string,
  value?: Value,
  kind?: string,
  fields?: Catalog['fields'],
) {
  const params = { ...values },
    inactive = { ...draft }
  if (value === undefined || value === '') delete params[key]
  else params[key] = value
  delete inactive[key]
  for (const dependent of dependents[key] ?? []) {
    const usable = enabled(dependent, params, key === 'lora.svd_drop_loud' ? 'calibration' : kind, fields)
    if (!usable && dependent in params) {
      inactive[dependent] = params[dependent]
      delete params[dependent]
    } else if (usable && dependent in inactive) {
      params[dependent] = inactive[dependent]
      delete inactive[dependent]
    }
  }
  return { params, inactive }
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
    if (failed) reasons.set(mode, [...(reasons.get(mode) ?? []), rule.detail])
  }
  return reasons
}
