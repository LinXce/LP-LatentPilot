import type { Catalog, Params, Value } from './types.ts'
const stepKey = 'training.max_steps',
  epochsKey = 'training.max_epochs'
export function enabled(key: string, p: Params) {
  if (key === 'training.huber_delta') return p['training.loss'] === 'huber'
  if (key === stepKey) return !(Number(p[epochsKey]) > 0)
  if (key === 'training.min_lr_ratio')
    return !['constant', undefined].includes(p['training.schedule'] as string)
  if (key === 'data.fixed_caption') return p['data.caption_format'] === 'fixed'
  if (key === 'lokr.alpha') return Number(p['lokr.rank'] ?? 16) !== 0
  return true
}
const dependents: Record<string, string> = {
  'training.loss': 'training.huber_delta',
  'training.schedule': 'training.min_lr_ratio',
  'data.caption_format': 'data.fixed_caption',
  'lokr.rank': 'lokr.alpha',
  [epochsKey]: stepKey,
}
// Only an intentional mode change parks an explicit override. Imported conflicts remain visible.
export function updateMode(values: Params, draft: Params | undefined, key: string, value?: Value) {
  const params = { ...values },
    inactive = { ...draft }
  if (value === undefined || value === '') delete params[key]
  else params[key] = value
  delete inactive[key]
  const dependent = dependents[key]
  if (dependent) {
    if (!enabled(dependent, params) && dependent in params) {
      inactive[dependent] = params[dependent]
      delete params[dependent]
    } else if (enabled(dependent, params) && dependent in inactive) {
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
