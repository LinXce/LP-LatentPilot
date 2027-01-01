import type { Params } from './types.ts'

export interface Crop {
  image: string
  exclude?: boolean
  x?: number
  y?: number
}
export type TagChange =
  { action: 'add' | 'remove'; tag: string } | { action: 'replace'; tag: string; to: string }
export type DatasetEdit = Crop | TagChange
export function validTag(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    !!value &&
    value.length <= 256 &&
    value.trim() === value &&
    !/[\p{C},]/u.test(value)
  )
}
export function validEdits(value: unknown): value is DatasetEdit[] {
  if (!Array.isArray(value) || value.length > 10000) return false
  const seen = new Set<string>()
  let rules = 0
  return value.every((v) => {
    if (!v || typeof v !== 'object' || Array.isArray(v)) return false
    const keys = Object.keys(v)
    if ('action' in v)
      return (
        ++rules <= 128 &&
        validTag(v.tag) &&
        (v.action === 'replace'
          ? keys.length === 3 && validTag(v.to)
          : keys.length === 2 && (v.action === 'add' || v.action === 'remove'))
      )
    const image = v.image
    if (
      typeof image !== 'string' ||
      image.length > 4096 ||
      /[\\:\p{C}]/u.test(image) ||
      image.split('/').some((s) => !s || s === '.' || s === '..') ||
      seen.has(image.toLowerCase())
    )
      return false
    seen.add(image.toLowerCase())
    return (
      keys.length > 1 &&
      keys.every(
        (k) =>
          k === 'image' ||
          (k === 'exclude' && typeof v.exclude === 'boolean') ||
          ((k === 'x' || k === 'y') && typeof v[k] === 'number' && v[k] >= 0 && v[k] <= 1),
      )
    )
  })
}
export function editsOf(params: Params): DatasetEdit[] {
  const value = params['data.edits']
  return validEdits(value) ? value : []
}
// Call on an editable copy when changing the source directory. A coincidentally
// identical filename in another dataset must not inherit a crop or exclusion.
export function detachImages(params: Params) {
  const tags = editsOf(params).filter((item) => 'action' in item)
  if (tags.length) params['data.edits'] = tags
  else delete params['data.edits']
  if (params['data.mask_directory']) {
    delete params['data.mask_directory']
    delete params['data.mask_invert']
    if (!params['data.alpha_mask']) delete params['data.mask_floor']
  }
}
export function previewLabels(text: string, rules: TagChange[]) {
  if (!rules.length) return text
  let items = text
    .split(',')
    .map((v) => v.trim())
    .filter(Boolean)
  for (const rule of rules) {
    if (rule.action === 'add') items.push(rule.tag)
    else if (rule.action === 'replace') items = items.map((v) => (v === rule.tag ? rule.to : v))
    else items = items.filter((v) => v !== rule.tag)
    items = [...new Set(items)]
  }
  return items.join(', ')
}
