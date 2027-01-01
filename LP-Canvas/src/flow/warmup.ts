import type { Block, Field, Params, Value } from './types.ts'

export const warmupSteps = 'training.warmup_steps'
export const warmupRatio = 'training.warmup_ratio'
export const warmupStart = 'training.warmup_start_ratio'
export const warmupKeys = [warmupSteps, warmupRatio] as const
export type WarmupKey = (typeof warmupKeys)[number]

export function isWarmup(key: string): key is WarmupKey {
  return key === warmupSteps || key === warmupRatio
}

export function warmupKey(p: Params): WarmupKey {
  // A selected ratio of 0 means off. Old files can have both fields with one set to zero.
  return Number(p[warmupRatio]) > 0 || (warmupRatio in p && !(warmupSteps in p)) ? warmupRatio : warmupSteps
}

export function warmupConflict(p: Params) {
  return Number(p[warmupSteps]) > 0 && Number(p[warmupRatio]) > 0
}

export function warmupValue(n: Block, key: WarmupKey, fields: Record<string, Field>) {
  const field = fields[key]
  const draft = n.params[key] ?? n.inactive?.[key]
  return typeof draft === 'number' &&
    Number.isFinite(draft) &&
    (key !== warmupSteps || Number.isSafeInteger(draft)) &&
    draft >= 0 &&
    (field.maximum === null || draft <= field.maximum)
    ? draft
    : Number(field.default)
}

// The selected unit owns the field even when warmup is disabled. Switching
// units never infers an update count from a ratio before batches are planned.
export function warmupChange(n: Block, key: WarmupKey, fields: Record<string, Field>, value?: Value) {
  const other = key === warmupSteps ? warmupRatio : warmupSteps
  const params = { ...n.params }
  const inactive = { ...n.inactive }
  if (other in params) inactive[other] = params[other]
  delete params[other]
  delete inactive[key]
  if (value === undefined && (n.kind === 'train_stage' || (key === warmupSteps && n.kind !== 'value')))
    delete params[key]
  else params[key] = value ?? fields[key].default
  if (n.kind !== 'value') {
    if (!Number(params[key]) && warmupStart in params) {
      inactive[warmupStart] = params[warmupStart]
      delete params[warmupStart]
    } else if (Number(params[key]) > 0 && !(warmupStart in params) && warmupStart in inactive) {
      params[warmupStart] = inactive[warmupStart]
      delete inactive[warmupStart]
    }
  }
  return { params, inactive }
}
