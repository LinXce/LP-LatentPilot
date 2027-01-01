import type { Check } from './checkReport'
import { applyTrial, type BatchGoal } from './tuning'
import type { Snapshot, Workflow } from './types'

interface MeasuredBatch {
  batch: number
  accumulation: number
  examples: number
  steps_per_epoch: number
  total_steps: number
  partial: boolean
  dropped: number
  it_per_sec: number
  median_it_per_sec: number
  peak_reserved_mib: number
}
export interface BatchAdvice {
  goal: BatchGoal
  current: MeasuredBatch
  suggested: MeasuredBatch
  measurements: number
  measured_at: number
  worst_reserved_mib: number
  budget_mib: number
  covered: number
}

function valid(row: MeasuredBatch) {
  return (
    Number.isInteger(row.batch) &&
    row.batch >= 1 &&
    row.batch <= 64 &&
    Number.isInteger(row.accumulation) &&
    row.accumulation >= 1 &&
    row.accumulation <= 8 &&
    row.partial === false &&
    row.dropped === 0 &&
    row.it_per_sec > 0 &&
    row.median_it_per_sec > 0 &&
    row.peak_reserved_mib > 0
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
    !(advice.worst_reserved_mib >= b.peak_reserved_mib && advice.budget_mib >= advice.worst_reserved_mib)
  )
    return
  const edge = flow.edges.find((e) => e.target === target && e.port === 'runtime')
  const host = flow.nodes.find((n) => n.id === edge?.source && n.kind === 'runtime')
  if (!host) return
  // Construct the two scalar edits here. Keep the existing acceleration policy
  // and allow the next check to re-evaluate all device and memory choices.
  return applyTrial(flow, host, target, snapshot, {
    id: `batch_${b.batch}`,
    changes: {},
    training: { batch_size: b.batch, gradient_accumulation_steps: b.accumulation },
    it_per_sec: b.it_per_sec,
  })
}
