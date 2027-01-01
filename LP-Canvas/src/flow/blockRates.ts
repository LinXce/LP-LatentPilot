import type { BlockRate, Value } from './types.ts'

export const isRateTable = (key: string) => key === 'lora.block_lr' || key === 'lokr.block_lr'
export function rateIssue(value: unknown, depth = 4096) {
  if (!Array.isArray(value) || value.length > depth) return '学习率区间过多或格式有误'
  const occupied = new Set<number>()
  for (const entry of value) {
    if (!entry || typeof entry !== 'object' || Object.keys(entry).length !== 3)
      return '请填写层号区间和倍率'
    const { start, end, ratio } = entry
    if (
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      start < 0 ||
      end < start ||
      end >= depth
    )
      return '层号范围 0–' + (depth - 1) + '，起点不能大于终点'
    if (!Number.isFinite(ratio) || ratio < 1e-6 || ratio > 1000)
      return '倍率范围 0.000001–1000，冻结层请使用训练范围'
    for (let i = start; i <= end; i++) {
      if (occupied.has(i)) return '第 ' + i + ' 层已有倍率'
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
    .map((r) => (r.start === r.end ? r.start : r.start + '–' + r.end) + ' 层 × ' + r.ratio)
    .join(' · ')
}
