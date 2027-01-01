import { tx } from '../i18n/core.ts'
import type { Block, Field, Params, Snapshot, Value } from './types.ts'
import type { ResolutionUse } from './trainingReport.ts'

export const resolutionKey = 'data.resolution'
export const mpKey = 'data.megapixels'
export const multiKey = 'data.resolutions'
export const stepKey = 'data.bucket_step'
export const sizeKeys = [resolutionKey, mpKey, multiKey] as const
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

// The active field is the mode. A missing setting keeps the original resolution default.
export function isSize(k: string): k is SizeKey {
  return k === resolutionKey || k === mpKey || k === multiKey
}
export function sizeKey(p: Params): SizeKey {
  if (Object.hasOwn(p, multiKey)) return multiKey
  return Object.hasOwn(p, mpKey) ? mpKey : resolutionKey
}
export function resolutionList(raw: unknown, field: Field) {
  const step = field.multiple_of || 1
  if (!Array.isArray(raw) || !raw.length) throw Error(tx('请至少保留一档分辨率，例如 512、768、1024'))
  if (raw.some((v) => !Number.isSafeInteger(v) || v < 64 || v > 2048 || v % step))
    throw Error(tx('每档请填 64～2048 之间的整数，且为 {0} 的倍数', step))
  return [...new Set<number>(raw)].sort((a, b) => a - b)
}
export function parseResolutions(text: string, field: Field) {
  const parts = text.split(/[\s,，、;；]+/u).filter(Boolean)
  return resolutionList(
    parts.map((part) => (/^\d+$/.test(part) ? Number(part) : NaN)),
    field,
  )
}
export function smallestSide(p: Params, fields: Record<string, Field>) {
  const key = sizeKey(p)
  const value = p[key] ?? fields[key]?.default
  if (key === multiKey && Array.isArray(value))
    return (value as number[]).reduce((a, v) => Math.min(a, v), Infinity)
  return key === mpKey ? Math.sqrt(Math.round(Number(value) * perMP)) : Number(value)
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
  const previous = n.params[before] ?? fields[before].default
  for (const size of sizeKeys) delete params[size]
  if (key === multiKey) {
    if (before !== key) inactive[before] = previous
    const list = value ?? (before !== key ? inactive[key] : undefined) ?? fields[key].default
    params[key] = resolutionList(list, fields[key])
    delete inactive[key]
    return { params, inactive }
  }
  let current = Number(previous)
  let from = before
  if (before === multiKey) {
    inactive[multiKey] = previous
    from =
      inactive[resolutionKey] !== undefined
        ? resolutionKey
        : inactive[mpKey] !== undefined
          ? mpKey
          : resolutionKey
    current = Number(inactive[from] ?? resolutionList(previous, fields[multiKey]).at(-1))
  }
  delete inactive[resolutionKey]
  delete inactive[mpKey]
  if (before === multiKey && from === key) {
    params[key] = current
    if (key === resolutionKey && n.inactive?.[mpKey] !== undefined) inactive[mpKey] = n.inactive[mpKey]
  } else if (key === before) {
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

// Keep newer settings editable when connected to an older v1 service. A
// preflight must never silently replace them with the default resolution.
export const optionalSizeFields = [mpKey, multiKey, stepKey] as const
export function sizeUpgrade(key: (typeof optionalSizeFields)[number]) {
  if (key === multiKey) return tx('当前引擎不支持多分辨率。请在任务结束后重启新版引擎，或切回单档分辨率。')
  if (key === stepKey)
    return tx('当前引擎不支持自定义分桶步长。请在任务结束后重启新版引擎，或将分桶步长重置为自动。')
  return tx('当前引擎不支持 MP。请在任务结束后退出旧服务并重启新版引擎，或切回分辨率。')
}
export function enableSizeEditor(live: Snapshot, bundled: Snapshot) {
  const part = live.capabilities.nodes.buckets?.module
  for (const key of optionalSizeFields) {
    for (const [pair, catalog] of Object.entries(live.catalogs)) {
      const field = bundled.catalogs[pair]?.fields[key]
      if (field && catalog.fields[resolutionKey] && !catalog.fields[key])
        catalog.fields[key] = { ...field, editorOnly: true }
    }
    if (part?.fields.includes(resolutionKey) && !part.fields.includes(key)) part.fields.push(key)
  }
}
