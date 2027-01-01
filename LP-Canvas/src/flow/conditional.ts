import type { Params, Value } from './types.ts'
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
