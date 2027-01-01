// DoRA is an option on the LoRA component. Each native component owns a
// separate draft and projection selection, even when two fields share a name.
export const methodNames = { lora: 'LoRA', lokr: 'LoKr', loha: 'LoHa', boft: 'BOFT' } as const
export type AdapterId = keyof typeof methodNames
export const adapterIds = Object.keys(methodNames) as AdapterId[]
export function isAdapter(value: string): value is AdapterId {
  return Object.hasOwn(methodNames, value)
}
export function fieldAdapter(key: string | undefined) {
  const prefix = key?.split('.', 1)[0]
  return prefix && isAdapter(prefix) ? prefix : undefined
}
export const projectionPairs = adapterIds.map((id) => [id + '.targets', id + '.projections'] as const)
