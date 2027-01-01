import { shallowReactive, watch } from 'vue'
import { labels, runs, target, points, type RunLabel } from './state'
import { data } from './assets'
import type { Progress, Run, Report } from './protocol'
import { finished } from './protocol'

export function isObserver(node: { kind: string }) {
  return ['chart', 'artifacts', 'gallery'].includes(node.kind)
}

interface Sample {
  row: Run
  points: Progress[]
  report?: Report
}
const memory = shallowReactive(new Map<string, Sample>())
export function forgetObservations(ids: Set<string>) {
  for (const [pair, sample] of memory) {
    if (ids.has(sample.row.id)) memory.delete(pair)
  }
}
const refFor = (workflow: string, task: string) => workflow + '/' + task

// Only the selected run has a stream. Switching targets retains a bounded
// per-branch view. Off-screen branches never own timers or fetches.
export function keepObservations() {
  return watch(
    [target, points, data],
    ([row, curve, report]) => {
      if (!row) return
      const k = refFor(row.workflow, row.target)
      if (!memory.has(k) && memory.size >= 12) memory.delete(memory.keys().next().value!)
      memory.set(k, { row, points: curve, report: report ?? row.result ?? undefined })
    },
    { flush: 'post' },
  )
}
function matching<T extends RunLabel>(rows: T[], workflow: string, task: string) {
  const pair = refFor(workflow, task)
  const recent: (T | Run)[] = rows.filter((r) => refFor(r.workflow, r.target) === pair)
  const chosen = memory.get(pair)?.row
  if (chosen && !recent.some((r) => r.id === chosen.id)) recent.unshift(chosen)
  return recent
}
export function recentFor(workflow: string, task: string) {
  return matching(labels.value ?? runs.value, workflow, task)
}
export function selectedRun(workflow: string, task: string) {
  return memory.get(refFor(workflow, task))?.row.id
}
export function observation(workflow: string, task: string) {
  const k = refFor(workflow, task)
  const saved = memory.get(k)
  const list = matching(runs.value, workflow, task)
  const live = saved && list.find((r) => r.id === saved.row.id)
  if (saved && (!live || live.seq <= saved.row.seq || finished(saved.row.status))) return saved
  const row = live ?? list[0]
  if (row) return { row, report: row.result || undefined, points: [] }
}
