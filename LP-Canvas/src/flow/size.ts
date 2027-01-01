import { tx } from '../i18n/core.ts'
import type { Block, Field, Params, Snapshot, Value } from './types.ts'
import type { ResolutionUse } from './trainingReport.ts'

export const resolutionKey = 'data.resolution'
export const mpKey = 'data.megapixels'
export const sizeKeys = [resolutionKey, mpKey] as const
export type SizeKey = (typeof sizeKeys)[number]
const perMP = 1_000_000

// A configured pixel budget is only a ceiling. Exclude buckets dropped in full.
export function trainingDimensions(rows?: ResolutionUse[], textSlider = false) {
  let largest: ResolutionUse | undefined
  let count = 0
  for (const row of rows ?? []) {
    if (!(row.kept > 0 && row.width > 0 && row.height > 0)) continue
    count++
    if (!largest || row.width * row.height > largest.width * largest.height) largest = row
  }
  if (!largest) return ''
  const size = largest.width + ' × ' + largest.height
  if (count === 1) return (textSlider ? tx('噪声尺寸 ') : tx('训练尺寸 ')) + size
  return tx('训练分桶 {0} 种，最大 {1}', count, size)
}

// The active field is the mode. A missing pair keeps the original resolution default.
export function isSize(k: string): k is SizeKey {
  return k === resolutionKey || k === mpKey
}
export function sizeKey(p: Params): SizeKey {
  return Object.hasOwn(p, mpKey) ? mpKey : resolutionKey
}
export function validMP(value: number) {
  return Number.isFinite(value) && Math.round(value * perMP) / perMP === value
}
export function alignedSide(mp: number, field: Field) {
  const stride = field.multiple_of || 1
  return Math.floor(Math.sqrt(Math.round(mp * perMP)) / stride) * stride
}
// Only reuse a local draft if its aligned side still matches the current one.
export function rememberedMP(n: Block, side: number, fields: Record<string, Field>) {
  const previous = n.inactive?.[mpKey]
  const mp = fields[mpKey]
  if (
    typeof previous !== 'number' ||
    !validMP(previous) ||
    (mp.minimum !== null && previous < mp.minimum) ||
    (mp.maximum !== null && previous > mp.maximum) ||
    alignedSide(previous, fields[resolutionKey]) !== side
  )
    return
  return previous
}
export function mpForSide(side: number) {
  return side ** 2 / perMP
}
export function sizeChange(n: Block, key: SizeKey, fields: Record<string, Field>, value?: Value) {
  const params = { ...n.params }
  const inactive = { ...n.inactive }
  const before = sizeKey(n.params)
  const side = fields[resolutionKey]
  const mp = fields[mpKey]
  const current = Number(n.params[before] ?? fields[before].default)
  delete params[resolutionKey]
  delete params[mpKey]
  delete inactive[resolutionKey]
  delete inactive[mpKey]
  if (key === before) {
    // An explicit resolution edit supersedes the parked MP value. A field reset
    // in MP mode restores the MP default without changing the unit.
    if (value !== undefined || n.kind === 'value' || key === mpKey)
      params[key] = value ?? fields[key].default
  } else if (key === resolutionKey) {
    params[resolutionKey] = alignedSide(current, side)
    inactive[mpKey] = current
  } else {
    // A direct round trip through an aligned side must not shrink the MP budget.
    params[mpKey] = rememberedMP(n, current, fields) ?? mpForSide(current)
  }
  const result = Number(params[key] ?? fields[key].default)
  const f = key === mpKey ? mp : side
  if (
    !Number.isFinite(result) ||
    (f.minimum !== null && result < f.minimum) ||
    (f.maximum !== null && result > f.maximum) ||
    (key === mpKey ? !validMP(result) : !Number.isInteger(result) || result % (side.multiple_of || 1) !== 0)
  )
    throw Error(tx('请先修正数据集处理的尺寸设置'))
  return { params, inactive }
}

// Old API v1 services can still edit and save MP workflows. Mark the extra
// field explicitly so a check never silently submits a smaller legacy budget.
export const mpUpgrade = () =>
  tx('当前引擎不支持 MP。请在任务结束后退出旧服务并重启新版引擎，或切回分辨率。')
export function enableSizeEditor(live: Snapshot, bundled: Snapshot) {
  for (const [pair, catalog] of Object.entries(live.catalogs)) {
    const field = bundled.catalogs[pair]?.fields[mpKey]
    if (field && catalog.fields[resolutionKey] && !catalog.fields[mpKey])
      catalog.fields[mpKey] = { ...field, editorOnly: true }
  }
  const part = live.capabilities.nodes.buckets?.module
  if (part?.fields.includes(resolutionKey) && !part.fields.includes(mpKey)) part.fields.push(mpKey)
}
