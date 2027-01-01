import type { Block, Field, Params, Value } from './types.ts'

export const steps = 'training.max_steps'
export const epochs = 'training.max_epochs'
export const durationKeys = [steps, epochs] as const
export type DurationKey = (typeof durationKeys)[number]

export function isDuration(key: string): key is DurationKey {
  return key === steps || key === epochs
}

// A zero epoch count in older files means step mode. Never guess a
// conversion: batches, bucketing and gradient accumulation affect it.
export function durationKey(p: Params): DurationKey {
  return Number(p[epochs]) > 0 ? epochs : steps
}
export function durationConflict(p: Params) {
  return Number(p[epochs]) > 0 && Object.hasOwn(p, steps)
}
export function durationValue(node: Block, key: DurationKey, fields: Record<string, Field>) {
  const f = fields[key]
  const saved = node.params[key] ?? node.inactive?.[key]
  return typeof saved === 'number' &&
    Number.isSafeInteger(saved) &&
    saved > 0 &&
    (f.maximum === null || saved <= f.maximum)
    ? saved
    : key === epochs
      ? 1
      : Number(f.default)
}

export function durationChange(
  node: Block,
  key: DurationKey,
  fields: Record<string, Field>,
  value?: Value,
) {
  const other = key === steps ? epochs : steps
  const params = { ...node.params },
    inactive = { ...node.inactive }
  if (Number(params[other]) > 0) inactive[other] = params[other]
  delete params[other]
  delete inactive[key]
  if (value === undefined && node.kind !== 'value' && key === steps) delete params[key]
  else params[key] = value ?? (key === epochs ? 1 : fields[key].default)
  return { params, inactive }
}
