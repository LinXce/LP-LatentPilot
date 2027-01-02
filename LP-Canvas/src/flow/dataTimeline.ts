import { tx } from '../i18n/core.ts'
import type { DataWindow, Plan } from './checkReport.ts'

export function stepRange(start: number, end = start) {
  return start === end ? tx('第 {0} 步', start) : tx('第 {0}–{1} 步', start, end)
}

export function epochRange(start: number, end = start) {
  return start === end ? tx('第 {0} 轮', start) : tx('第 {0}–{1} 轮', start, end)
}

export type EpochWindow = Pick<
  DataWindow,
  'start' | 'end' | 'total_epochs' | 'steps_per_epoch' | 'epoch_offset'
>

// Keep the dashboard, scheduled stop and resume preview on the same
// one-based epoch/step mapping as lp_trainer.plan.cursor.
export function windowAt<T extends EpochWindow>(plan: { data_stages?: T[] }, update: number) {
  const rows = plan.data_stages
  return rows?.find((r) => update <= r.end) ?? rows?.at(-1)
}

export function epochAt(plan: { data_stages?: EpochWindow[]; steps_per_epoch: number }, update: number) {
  const row = windowAt(plan, update)
  return row
    ? row.epoch_offset + Math.ceil((update - row.start + 1) / row.steps_per_epoch)
    : Math.ceil(update / (plan.steps_per_epoch || 1))
}

export function nextEpochEvent(rows: EpochWindow[], after: number, every: number) {
  if (!every) return Infinity
  for (const row of rows) {
    if (after >= row.end) continue
    const base = row.start - 1
    const complete = row.epoch_offset + Math.floor(Math.max(0, after - base) / row.steps_per_epoch)
    const epoch = (Math.floor(complete / every) + 1) * every
    if (epoch <= row.epoch_offset + row.total_epochs)
      return Math.min(row.end, base + (epoch - row.epoch_offset) * row.steps_per_epoch)
  }
  return Infinity
}

export function epochEnd(plan: Plan, epoch: number) {
  const row = plan.data_stages?.find((r) => epoch <= r.epoch_offset + r.total_epochs)
  return row
    ? Math.min(row.end, row.start - 1 + (epoch - row.epoch_offset) * row.steps_per_epoch)
    : Math.min(plan.total_steps, epoch * (plan.steps_per_epoch || 1))
}
