import type { Run, Progress } from './protocol.ts'
import { stages } from './operatorEvents.ts'

const positive = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n) && n > 0

export function timingStats(run: Run) {
  const final = run.result?.metrics
  if (final?.profile_truncated || positive(final?.profile_updates)) return final
  const event = run.performance?.find((e) => e.event === 'kernel_profile')
  if (event?.truncated) return { profile_truncated: 1 }
  if (
    !event ||
    !Number.isSafeInteger(event.updates) ||
    !positive(event.updates) ||
    !['cpu', 'cuda'].includes(event.clock ?? '')
  )
    return
  const stats: Record<string, number> = {
    profile_updates: event.updates,
    profile_cuda: Number(event.clock === 'cuda'),
  }
  for (const key of Object.keys(stages)) {
    const value = event.mean_ms?.[key]
    if (positive(value)) stats['profile_' + key + '_ms'] = value
  }
  return stats
}

// The logged it/s is already a rolling average. Compute distributions from
// per-update wall times, never by inverting those smoothed rates.
export function recentUpdates(points: Progress[], start: number) {
  const last = points.at(-1)
  const skipFirst = !!last && last.step > start + 1
  const rows = points
    .slice(-128)
    .flatMap((p) =>
      positive(p.update_seconds) && p.step > start + Number(skipFirst)
        ? [{ step: p.step, seconds: p.update_seconds, examples: p.examples }]
        : [],
    )
  if (!rows.length) return
  const elapsed = rows.reduce((n, r) => n + r.seconds, 0)
  const sorted = rows.map((r) => r.seconds).sort((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  const median = sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
  const p90 = sorted[Math.ceil(sorted.length * 0.9) - 1]
  const bySize = new Map<number, { size: number; count: number; duration: number }>()
  let examples = 0,
    complete = true
  for (const r of rows) {
    const n = r.examples
    if (!positive(n) || !Number.isSafeInteger(n)) {
      complete = false
      continue
    }
    examples += n
    const bucket = bySize.get(n) ?? { size: n, count: 0, duration: 0 }
    bucket.count++
    bucket.duration += r.seconds
    bySize.set(n, bucket)
  }
  return {
    rows,
    median,
    p90,
    peak: sorted[sorted.length - 1],
    start: rows[0].step,
    end: rows.at(-1)!.step,
    speed: rows.length / elapsed,
    throughput: complete ? examples / elapsed : undefined,
    groups: complete ? [...bySize.values()].sort((a, b) => a.size - b.size) : [],
  }
}

export function scheduleChanges(run: Run) {
  return (run.performance ?? [])
    .filter(
      (e) =>
        ['residency', 'activation_policy'].includes(e.event) && typeof e.message === 'string' && e.message,
    )
    .slice(-8)
    .reverse()
}
