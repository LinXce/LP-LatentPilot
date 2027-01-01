import { fieldAdapter } from './methods.ts'
import { tx } from '../i18n/core.ts'
import type { BlockRate, Value } from './types.ts'

export const isRateTable = (key: string) => !!fieldAdapter(key) && key.endsWith('.block_lr')
export function rateIssue(value: unknown, depth = 4096) {
  if (!Array.isArray(value) || value.length > depth) return tx('学习率区间过多或格式有误')
  const occupied = new Set<number>()
  for (const entry of value) {
    if (!entry || typeof entry !== 'object' || Object.keys(entry).length !== 3)
      return tx('请填写层号区间和倍率')
    const { start, end, ratio } = entry
    if (
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      start < 0 ||
      end < start ||
      end >= depth
    )
      return tx('层号范围 0–{0}，起点不能大于终点', depth - 1)
    if (!Number.isFinite(ratio) || ratio < 1e-6 || ratio > 1000)
      return tx('倍率范围 0.000001–1000，冻结层请使用训练范围')
    for (let i = start; i <= end; i++) {
      if (occupied.has(i)) return tx('第 {0} 层已有倍率', i)
      occupied.add(i)
    }
  }
  return ''
}
export function rates(value: Value): BlockRate[] {
  return !rateIssue(value) ? (value as BlockRate[]) : []
}
export function nextRange(rows: BlockRate[], depth: number) {
  let start = 0
  for (const r of [...rows].sort((a, b) => a.start - b.start)) {
    if (r.start > start) return { start, end: r.start - 1, ratio: 1 }
    start = r.end + 1
  }
  if (start < depth) return { start, end: depth - 1, ratio: 1 }
}

export function rateText(value: Value) {
  return rates(value)
    .map((r) => tx('{0} 层 × {1}', r.start === r.end ? r.start : r.start + '–' + r.end, r.ratio))
    .join(' · ')
}
