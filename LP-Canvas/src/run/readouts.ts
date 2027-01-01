import { currentStep, finished, stagePhase, updateRate, type Run } from './protocol.ts'

function nonnegative(value?: number): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

export function remainingSeconds(run: Run) {
  const p = run.progress
  if (
    !p ||
    p.step !== currentStep(run) ||
    !stagePhase(run).training ||
    run.live?.paused ||
    !nonnegative(p.eta_seconds)
  )
    return
  const stop = run.live?.stop_step
  if (stop && stop < p.total_steps && p.it_per_sec > 0) return Math.max(0, stop - p.step) / p.it_per_sec
  return p.eta_seconds
}

// The worker's clock starts at training setup, not submission to the queue.
// On reconnect the training event provides the same origin as the live stream.
function elapsedSeconds(run: Run, now: number) {
  const p = run.progress
  const result = run.result?.metrics?.seconds
  if (finished(run.status) && nonnegative(result)) return result
  const measured = nonnegative(p?.elapsed_seconds) ? p.elapsed_seconds : undefined
  if (run.status !== 'running' || run.stage !== 'train') return measured
  if (measured != null && p?.time) return measured + Math.max(0, now - p.time)
  const start = run.performance?.find((e) => e.event === 'training')
  if (start?.time && nonnegative(start.setup_seconds))
    return Math.max(measured ?? 0, now - start.time + start.setup_seconds)
  return measured
}

export function readouts(run: Run, now: number) {
  const step = currentStep(run)
  const p = run.progress?.step === step ? run.progress : undefined
  const stats = finished(run.status) ? run.result?.metrics : undefined
  const updates = p ? p.step - run.start_step : 0
  const updateSeconds = stats?.update_seconds ?? p?.total_update_seconds
  const elapsed = elapsedSeconds(run, now)
  const left = remainingSeconds(run)
  // ETA was measured at the last update. Ticking the elapsed clock must not
  // push the projected finish back by another second every second.
  const measured = nonnegative(p?.elapsed_seconds) ? p.elapsed_seconds : elapsed
  return {
    step,
    epoch: p?.epoch,
    lr: p?.lr,
    currentSpeed: p?.it_per_sec,
    averageSpeed:
      (stats && updateRate(stats)) ??
      (p?.total_update_seconds && updates > 0
        ? updateRate({ updated: updates, update_seconds: p.total_update_seconds })
        : undefined),
    currentLoss: p?.loss,
    averageLoss: stats?.average_loss ?? p?.average_loss,
    elapsed,
    estimated: measured == null || left == null ? undefined : Math.max(elapsed ?? 0, measured + left),
    updateSeconds,
  }
}
