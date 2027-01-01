import { computed, ref, shallowRef } from 'vue'
import { appendTraces, emptyTraces } from './traces'
import { applyEvents, finished, type Run, type EventRow, type Progress, logPageSize } from './protocol'
import type { Sample } from './queueHints'

// Shared view data only. Reading queue status must not start polling, load
// the workflow editor or consume a pending submission from browser storage.
export const comparisonNode = ref('')
export const activeCount = ref(0)
// The software update page needs fresh counts while a restart is offered.
export const reviewingUpdate = ref(false)
export const expanded = ref(false)
export const compactRun = shallowRef<Sample>()
export const executing = ref(false)
export const reachedEnd = ref(false)
export function syncQueue(active: number, running: boolean, sample?: Sample) {
  if (active || panel.value) reachedEnd.value = false
  else if (activeCount.value) reachedEnd.value = true
  activeCount.value = active
  executing.value = running
  compactRun.value = active ? sample : undefined
}
export const runs = shallowRef<Run[]>([])
export const historyRevision = ref<number>()
export const queueHead = ref('')
export const target = shallowRef<Run>()
// Every progress event replaces the run snapshot. Selection only changes
// when the user switches jobs or the selected record disappears.
export const selectedRunId = computed(() => target.value?.id)
export const points = shallowRef<Progress[]>([])
export const traces = shallowRef(emptyTraces())
export const logs = shallowRef<EventRow[]>([])
export const runTabs = ['指标', '性能', '日志', '样图', '产物', '快照', '对比']
export const panel = ref(globalThis.location?.hash === '#runs'),
  tab = ref('指标'),
  paused = ref(false),
  lost = ref(false)
export const actionPending = ref(false),
  page = ref(0),
  total = ref(0)
export const live = computed(() => runs.value.filter((r) => !finished(r.status)))
export const editorVisible = ref(true)
// Fetch small labels once per workflow, never per training branch.
export type RunLabel = Pick<Run, 'id' | 'workflow' | 'target' | 'name' | 'status'>
export const labels = shallowRef<RunLabel[]>()

export function clearObservation() {
  target.value = undefined
  points.value = []
  traces.value = emptyTraces()
  logs.value = []
}

// Final reports and annotations may change without new log entries. Only
// reuse a complete window for the very same run and committed event cursor.
export function hasEventWindow(row: Run) {
  const current = target.value
  return (
    current?.id === row.id &&
    current.created === row.created &&
    current.seq === row.seq &&
    logs.value.at(-1)?.seq === row.seq &&
    current.progress?.step === row.progress?.step
  )
}

// A missing sequence requires a fresh server snapshot. Don't publish any
// part of a batch until the whole sequence has been checked.
export function receiveEvents(batch: EventRow[]) {
  const row = target.value
  if (!row) return false
  const next = applyEvents(row, batch, points.value)
  if (!next) return false
  if (!next.events.length) return true
  logs.value = logs.value.concat(next.events).slice(-logPageSize)
  points.value = next.points
  traces.value = appendTraces(traces.value, next.received)
  target.value = next.run
  return true
}
