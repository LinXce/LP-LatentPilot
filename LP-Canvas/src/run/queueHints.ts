import {
  currentStep,
  duration,
  finished,
  percent,
  speed,
  stageText,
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
  const phase = stageText(run)
  const total = run.plan.total_steps
  const step = currentStep(run)
  const steps = total > 0 && step > 0 ? step + ' / ' + total + ' 步' : ''
  const rate = run.progress?.it_per_sec
  const eta = run.progress?.eta_seconds
  // Sampling iterations are not optimizer updates. An old ETA is misleading
  // while saving, stopping, validating, or verifying the output.
  const training = run.status === 'running' && run.stage === 'train' && phase === '训练'
  const detail = [
    training && rate ? speed(rate) : '',
    training && eta != null && eta > 0 ? '预计剩余 ' + duration(eta) : '',
  ]
    .filter(Boolean)
    .join(' · ')
  return { phase, steps, detail, percent: percent(run) }
}
export function resultLine(row?: Outcome) {
  if (!row || !finished(row.status)) return '任务已结束 · 查看结果'
  const action = reportTab(row.status)
  return statuses[row.status] + ' · ' + (action === '指标' ? '查看任务' : '查看' + action)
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
