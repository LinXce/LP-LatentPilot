import { captionAllowed, captionDependents } from './captions.ts'
import type { Catalog, Params, Value } from './types.ts'
const stepKey = 'training.max_steps',
  epochsKey = 'training.max_epochs'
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
  'runtime.auto_offload',
  'runtime.offload_blocks',
  'runtime.vram_budget_gib',
  'runtime.train_reserve_gib',
  'runtime.text_reserve_gib',
  'runtime.vae_tiling',
]
export function enabled(key: string, p: Params, kind?: string) {
  if (p['runtime.low_vram'] && placementKeys.includes(key)) return false
  if (key === 'runtime.kernel_mode')
    return (
      kind === 'kernels' ||
      p['runtime.compute_mode'] === 'fast_bf16' ||
      p['runtime.compute_mode'] === 'fast_int8'
    )
  if (key === 'lora.mod_alpha') return Number(p['lora.mod_rank']) > 0
  const muon = p['training.optimizer'] === 'muon'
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
  if (key === 'training.eps') return p['training.optimizer'] !== 'lion'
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
  if (key === 'training.warmup_steps') return !(Number(p['training.warmup_ratio']) > 0)
  if (key === stepKey) return !(Number(p[epochsKey]) > 0)
  if (key === 'training.min_lr_ratio')
    return !['constant', undefined].includes(p['training.schedule'] as string)
  if (key.startsWith('data.')) return captionAllowed(key, p)
  if (key === 'lokr.alpha') return Number(p['lokr.rank'] ?? 16) !== 0
  return true
}
const dependents: Record<string, string[]> = {
  'data.caption_format': captionDependents,
  'runtime.compute_mode': ['runtime.kernel_mode'],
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
  ].map((k) => 'training.' + k),
  'training.loss': ['training.huber_delta'],
  'training.schedule': ['training.min_lr_ratio'],
  'training.warmup_ratio': ['training.warmup_steps'],
  'lokr.rank': ['lokr.alpha'],
  [epochsKey]: [stepKey],
}
// Only an intentional mode change parks an explicit override. Imported conflicts remain visible.
export function updateMode(values: Params, draft: Params | undefined, key: string, value?: Value) {
  const params = { ...values },
    inactive = { ...draft }
  if (value === undefined || value === '') delete params[key]
  else params[key] = value
  delete inactive[key]
  for (const dependent of dependents[key] ?? []) {
    const usable = enabled(dependent, params, key === 'lora.svd_drop_loud' ? 'calibration' : undefined)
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
