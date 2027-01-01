import { tx } from '../i18n/core.ts'
import {
  currentStep,
  duration,
  finished,
  percent,
  speed,
  stagePhase,
  statuses,
  type Run,
} from './protocol.ts'

// /monitor omits identifiers and private fields. Never infer identity from a name.
export type Sample = Pick<Run, 'name' | 'stage' | 'status' | 'activity' | 'start_step'> & {
  plan: Pick<Run['plan'], 'total_steps'>
  progress: Pick<NonNullable<Run['progress']>, 'step' | 'it_per_sec' | 'eta_seconds'> | null
}
export type Outcome = Pick<Run, 'name' | 'id' | 'status'>
export function reportTab(status: Run['status']) {
  if (status === 'succeeded' || status === 'stopped') return '产物'
  if (status === 'interrupted' || status === 'failed') return '日志'
  return '指标'
}
export function runningLine(run: Sample) {
  const { text: phase, training } = stagePhase(run)
  const total = run.plan.total_steps
  const step = currentStep(run)
  const steps = total > 0 && step > 0 ? tx('{0} / {1} 步', step, total) : ''
  const rate = run.progress?.it_per_sec
  const eta = run.progress?.eta_seconds
  // Sampling iterations are not optimizer updates. An old ETA is misleading
  // while saving, stopping, validating, or verifying the output.
  const detail = [
    training && rate ? speed(rate) : '',
    training && eta != null && eta > 0 ? tx('预计剩余 {0}', duration(eta)) : '',
  ]
    .filter(Boolean)
    .join(' · ')
  return { phase, steps, detail, percent: percent(run) }
}
export function resultLine(row?: Outcome) {
  if (!row || !finished(row.status)) return tx('任务已结束 · 查看结果')
  const action = reportTab(row.status)
  return statuses[row.status] + ' · ' + (action === '指标' ? tx('查看任务') : tx('查看{0}', tx(action)))
}
export function followTask(selected: Outcome | undefined, rows: Outcome[]) {
  if (selected && !finished(selected.status)) return selected
  return (
    rows.find((row) => !finished(row.status) && row.status !== 'queued') ??
    rows.findLast((row) => row.status === 'queued')
  )
}
export function latestResult(tracked: Outcome | undefined, rows: Outcome[], current?: Outcome) {
  if (!tracked) return
  if (current?.id === tracked.id && finished(current.status)) return current
  return rows.find((row) => row.id === tracked.id && finished(row.status))
}
