import { tx, messageMap } from '../i18n/core.ts'
import { effective } from './modules.ts'
import { offline, branchCatalog } from './graph.ts'
import { layerPlan } from './layerPlan.ts'
import { modelProfile, estimateLoRA } from './layers.ts'
import type { Block, Workflow, Snapshot } from './types.ts'

export const rankKey = 'lora.block_ranks'
export const distributions = messageMap({
  parameters: '各层均分参数',
  equal: '各层同等 Rank',
  current: '保持原有比例',
  early: '前层优先',
  late: '后层优先',
})
export type Distribution = keyof typeof distributions
export type RankRow = {
  id: number
  names: string[]
  inherited: number
  fixedRanks: number[]
  // Each additional unit of Rank adds one column and one row per projection.
  unit: number
  fixed: number
  max: number
}

export function rankBudget(w: Workflow, host: Block, snapshot: Snapshot = offline) {
  const layout = modelProfile(w, host, snapshot)
  if (!layout) return
  const p = effective(w, host)
  const base = Number(p['lora.rank'] ?? branchCatalog(w, host, snapshot).fields['lora.rank']?.default)
  const rows = new Map<number, RankRow>()
  const plan = layerPlan(w, host, snapshot, undefined, (id, names, rank, fixed) => {
    const row: RankRow = rows.get(id) ?? {
      id,
      names: [],
      inherited: base,
      fixedRanks: [],
      unit: 0,
      fixed: 0,
      max: 256,
    }
    row.names.push(...names)
    const unit = estimateLoRA(1, names, 1, layout)
    if (fixed) {
      if (!row.fixedRanks.includes(rank)) row.fixedRanks.push(rank)
      row.fixed += rank * unit
    } else {
      row.inherited = rank
      row.unit += unit
      row.max = Math.min(row.max, ...names.flatMap((name) => layout.sizes[name]))
    }
    if (p['lora.dora']) row.fixed += names.reduce((n, name) => n + layout.sizes[name][1], 0)
    rows.set(id, row)
  })
  if (!plan || plan.conflict || !Number.isInteger(base) || !rows.size) return
  const layers = [...rows.values()].sort((a, b) => a.id - b.id)
  const variable = layers.filter((r) => r.unit > 0)
  const fixed = plan.parameters - variable.reduce((sum, r) => sum + r.inherited * r.unit, 0)
  const initial = (p[rankKey] ?? []) as number[]
  return { layout, layers, variable, base, initial, fixed, total: plan.parameters, dora: !!p['lora.dora'] }
}
export type RankBudget = NonNullable<ReturnType<typeof rankBudget>>
export type RankValues = Record<number, number>

export function currentRanks(plan: RankBudget): RankValues {
  return Object.fromEntries(plan.variable.map((r) => [r.id, r.inherited]))
}

export function rankLimits(plan: RankBudget, pins: RankValues) {
  let min = plan.fixed,
    max = plan.fixed
  for (const r of plan.variable) {
    const locked = pins[r.id]
    if (locked != null && (!Number.isInteger(locked) || locked < 1 || locked > r.max))
      throw Error(tx('第 {0} 层 Rank 应为 1–{1} 的整数', r.id, r.max))
    min += r.unit * (locked ?? 1)
    max += r.unit * (locked ?? r.max)
  }
  return { min, max }
}

export function allocateRanks(plan: RankBudget, budget: number, mode: Distribution, pins: RankValues) {
  const { min, max } = rankLimits(plan, pins)
  if (!Number.isSafeInteger(budget) || budget < min)
    throw Error(tx('当前选择至少需要 {0} 个参数', min.toLocaleString()))
  const result = { ...pins }
  let remaining = Math.min(max, budget) - plan.fixed
  const open = plan.variable.flatMap((r, i) => {
    if (pins[r.id] != null) {
      remaining -= r.unit * pins[r.id]
      return []
    }
    const pos = i / Math.max(1, plan.variable.length - 1)
    const weight = {
      parameters: 1 / r.unit,
      equal: 1,
      current: r.inherited,
      early: 2 - pos,
      late: 1 + pos,
    }[mode]
    return [{ ...r, weight }]
  })
  if (!open.length) return result
  // Solve a common scale with floor/cap saturation, then distribute integer
  // remainders. The same workflow and budget always produce the same table.
  let low = 0,
    high = Math.max(...open.map((r) => r.max / r.weight))
  for (let i = 0; i < 54; i++) {
    const scale = (low + high) / 2
    const cost = open.reduce((s, r) => s + r.unit * Math.max(1, Math.min(r.max, scale * r.weight)), 0)
    if (cost <= remaining) low = scale
    else high = scale
  }
  for (const r of open) {
    const value = Math.max(1, Math.min(r.max, Math.floor(low * r.weight)))
    result[r.id] = value
    remaining -= r.unit * value
  }
  // Ranks cannot be fractional. If a costly layer doesn't fit, try the next
  // one and keep any final remainder below the cheapest eligible increment.
  const priority = (r: (typeof open)[number]) => low * r.weight - result[r.id]
  while (remaining > 0) {
    const row = open
      .filter((r) => r.unit <= remaining && result[r.id] < r.max)
      .sort((a, b) => priority(b) - priority(a) || a.id - b.id)[0]
    if (!row) break
    result[row.id]++
    remaining -= row.unit
  }
  return result
}

export function rankTable(plan: RankBudget, values: RankValues) {
  // Keep dormant entries so changing a layer selection does not erase a draft.
  const table = [...plan.initial]
  for (const r of plan.variable) {
    const rank = values[r.id]
    if (!Number.isInteger(rank) || rank < 1 || rank > r.max) throw Error(tx('第 {0} 层 Rank 无效', r.id))
    while (table.length <= r.id) table.push(0)
    table[r.id] = rank
  }
  return table
}
