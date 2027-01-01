import type { Check } from './checkReport'
import { applyBatchSplit, type BatchGoal } from './tuning'
import type { Snapshot, Workflow } from './types'

interface Batch {
  batch: number
  accumulation: number
  examples: number
  steps_per_epoch: number
  total_steps: number
  partial: boolean
  dropped: number
}
interface MeasuredBatch extends Batch {
  it_per_sec: number
  median_it_per_sec: number
  peak_reserved_mib: number
}
interface MeasuredAdvice {
  goal: BatchGoal
  current: MeasuredBatch
  suggested: MeasuredBatch
  measurements: number
  measured_at: number
  worst_reserved_mib: number
  budget_mib: number
  covered: number
}

interface Estimate {
  goal: 'fit'
  current: Batch & { planned_bytes: number }
  suggested: Batch & { planned_bytes: number }
  available_bytes: number
}
export type BatchAdvice = MeasuredAdvice | Estimate

function valid(row: Batch) {
  return (
    Number.isInteger(row.batch) &&
    row.batch >= 1 &&
    row.batch <= 64 &&
    Number.isInteger(row.accumulation) &&
    row.accumulation >= 1 &&
    row.accumulation <= 8 &&
    row.partial === false &&
    row.dropped === 0
  )
}

function evidence(advice: BatchAdvice, check: Check) {
  if (advice.goal === 'fit') {
    const schedule = check.estimates?.schedule
    const { current: a, suggested: b, available_bytes: free } = advice
    return (
      Number.isSafeInteger(free) &&
      Number.isSafeInteger(a.planned_bytes) &&
      Number.isSafeInteger(b.planned_bytes) &&
      schedule?.planned_bytes === a.planned_bytes &&
      schedule?.available_bytes === free &&
      schedule?.shortfall_bytes === a.planned_bytes - free &&
      a.planned_bytes > free &&
      b.planned_bytes <= free &&
      b.planned_bytes > 0 &&
      b.batch < a.batch
    )
  }
  return (
    [advice.current, advice.suggested].every((row) =>
      [row.it_per_sec, row.median_it_per_sec, row.peak_reserved_mib].every(
        (v) => Number.isFinite(v) && v > 0,
      ),
    ) &&
    Number.isFinite(advice.budget_mib) &&
    advice.worst_reserved_mib >= advice.suggested.peak_reserved_mib &&
    advice.budget_mib >= advice.worst_reserved_mib
  )
}

export function batchAdjustment(flow: Workflow, snapshot: Snapshot, check: Check) {
  const advice = check.batch_offer
  const target = flow.target
  if (
    !advice ||
    check.scope !== 'train' ||
    check.state !== 'ready' ||
    check.target !== target ||
    check.error ||
    check.effective?.resume?.state
  )
    return
  const { current: a, suggested: b } = advice
  const args = check.effective?.training
  const effective = a.batch * a.accumulation
  if (
    !valid(a) ||
    !valid(b) ||
    a.batch === b.batch ||
    a.batch !== args?.batch_size ||
    a.accumulation !== args?.gradient_accumulation_steps ||
    effective !== b.batch * b.accumulation ||
    effective > 64 ||
    a.examples !== b.examples ||
    a.steps_per_epoch !== b.steps_per_epoch ||
    a.total_steps !== b.total_steps ||
    a.total_steps !== check.plan?.total_steps ||
    a.steps_per_epoch !== check.plan?.steps_per_epoch ||
    a.examples !== check.plan?.examples ||
    !evidence(advice, check)
  )
    return
  const edge = flow.edges.find((e) => e.target === target && e.port === 'runtime')
  const host = flow.nodes.find((n) => n.id === edge?.source && n.kind === 'runtime')
  if (!host) return
  // Construct the two scalar edits here. Keep the existing acceleration policy
  // and allow the next check to re-evaluate all device and memory choices.
  return applyBatchSplit(flow, host, target, snapshot, b.batch, b.accumulation)
}
