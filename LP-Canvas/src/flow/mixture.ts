import type { Block, Params, Value } from './types.ts'

export const repeatKey = 'data.repeats'
export const shareKey = 'data.sampling_share'
export const mixtureKeys = [repeatKey, shareKey] as const
export type MixtureKey = (typeof mixtureKeys)[number]
export function isMixture(key: string): key is MixtureKey {
  return key === repeatKey || key === shareKey
}
export const mixtureKey = (p: Params) => (Number(p[shareKey]) > 0 ? shareKey : repeatKey)
export function mixtureChange(n: Block, key: MixtureKey, value?: Value) {
  const params = { ...n.params }
  const inactive = { ...n.inactive }
  const other = key === repeatKey ? shareKey : repeatKey
  if (Number(params[other]) > 0) inactive[other] = params[other]
  delete params[other]
  delete inactive[key]
  if (value === undefined && n.kind !== 'value') delete params[key]
  else params[key] = value ?? (key === repeatKey ? 1 : 0)
  return { params, inactive }
}
