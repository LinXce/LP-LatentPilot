import { computed, ref, shallowRef, watch } from 'vue'
import { current, doc, inspector, readonly } from '../flow/editor'
import { watchVisibility } from '../visibility'
import { appendTraces, emptyTraces, historyWindow, type Traces } from './traces'
import { api, ApiError, notify, online, reconnect, snapshot } from '../client'
import { checkedFlow, check, dismiss } from '../flow/preflight'
import { engineFlow } from '../flow/outputLinks'
import {
  applyEvents,
  finished,
  type Run,
  type EventRow,
  type EventPage,
  type Progress,
  type History,
} from './protocol'
import { id } from '../flow/graph'
import type { Workflow } from '../flow/types'

import type { Sample } from './queueHints'
const storage = 'lp.canvas.observed'
const retryKey = 'lp.canvas.pending'
export const comparisonNode = ref('')
export const connected = computed(
  () => online.value && snapshot.value.capabilities.features.includes('queue'),
)
export const activeCount = ref(0)
export const expanded = ref(false)
export const compactRun = shallowRef<Sample>()
export const executing = ref(false)
export const reachedEnd = ref(false)
function syncQueue(active: number, running: boolean, sample?: Sample) {
  if (active || panel.value) reachedEnd.value = false
  else if (activeCount.value) reachedEnd.value = true
  activeCount.value = active
  executing.value = running
  compactRun.value = active ? sample : undefined
}
export const canSubmit = computed(
  () =>
    connected.value &&
    ['stream', 'control', 'checks'].every((feature) =>
      snapshot.value.capabilities.features.includes(feature),
    ),
)
export const runs = shallowRef<Run[]>([])
export const target = shallowRef<Run>()
export const points = shallowRef<Progress[]>([])
export const traces = shallowRef(emptyTraces())
export async function readMetrics(row: Run, signal?: AbortSignal) {
  const page = await api<{ events: Progress[]; previous?: Partial<Traces> }>(
    '/runs/' +
      encodeURIComponent(row.id) +
      '/events?metrics=true&compact=true&limit=1000&before=' +
      (row.seq + 1),
    undefined,
    true,
    signal,
  )
  return historyWindow(page)
}
export const logs = shallowRef<EventRow[]>([])
export const panel = ref(globalThis.location?.hash === '#runs'),
  tab = ref('指标'),
  paused = ref(false),
  lost = ref(false)
export const busy = ref(false),
  actionPending = ref(false),
  page = ref(0),
  total = ref(0),
  issue = ref('')
export const pending = shallowRef(readPending())
export const live = computed(() => runs.value.filter((r) => !finished(r.status)))
export const editorVisible = ref(true)
const panelVisible = computed(() => editorVisible.value && panel.value)
export const detail = computed(
  () =>
    editorVisible.value &&
    (panel.value || doc.value.nodes.some((n) => ['chart', 'artifacts', 'gallery'].includes(n.kind))),
)
// Fetch small labels once per workflow, never per training branch.
export type RunLabel = Pick<Run, 'id' | 'workflow' | 'target' | 'name' | 'status'>
export const labels = shallowRef<RunLabel[]>()
const labelQuery = computed(() =>
  editorVisible.value &&
  !detail.value &&
  inspector.value &&
  !readonly.value &&
  current.value?.kind === 'train'
    ? '&workflow=' + encodeURIComponent(doc.value.id)
    : '',
)
let key = '',
  generation = 0,
  // A final status event can arrive just before a tab is hidden. Its full
  // report is only available in the next authoritative task snapshot.
  awaitingReport = false,
  stream: EventSource | undefined,
  retryTimer = 0,
  suspended = false,
  listing: AbortController | undefined,
  reading: AbortController | undefined
type Request = {
  request_id: string
  check_id: string
  target: string
  flow: Workflow
  allow_download: boolean
}
function readPending() {
  try {
    return JSON.parse(sessionStorage.getItem(retryKey) || 'null') as Request | null
  } catch {
    return null
  }
}
function remember(req: Request | null) {
  pending.value = req
  try {
    if (req) sessionStorage.setItem(retryKey, JSON.stringify(req))
    else sessionStorage.removeItem(retryKey)
  } catch {
    /* keep in memory */
  }
}
function cancelList() {
  listing?.abort()
  listing = undefined
}
function closeStream() {
  reading?.abort()
  reading = undefined
  stream?.close()
  stream = undefined
  window.clearTimeout(retryTimer)
  retryTimer = 0
  generation++
}
function rememberKey(run: Run) {
  try {
    localStorage.setItem(storage, run.id)
  } catch {
    /* current page still works */
  }
}
function preferred() {
  try {
    return localStorage.getItem(storage) || ''
  } catch {
    return ''
  }
}
function autoRetry() {
  if (suspended) return
  if (retryTimer) window.clearTimeout(retryTimer)
  retryTimer = window.setTimeout(async () => {
    if (lost.value || !online.value) await reconnect()
    if (suspended) return
    if (connected.value) await refresh(true)
    else if (key || panel.value) autoRetry()
  }, 2200)
}
export async function refresh(force = false) {
  if (suspended || listing || !connected.value) return
  const request = (listing = new AbortController())
  const signal = AbortSignal.any([request.signal, AbortSignal.timeout(15000)])
  const offset = page.value
  try {
    const compact = !detail.value && snapshot.value.capabilities.features.includes('monitor')
    if (compact) {
      // Idle or paused with no worker: counts are enough. Otherwise use the
      // existing bounded sample in the same poll. Do not open a second stream.
      const sample = editorVisible.value && activeCount.value > 0 && (!paused.value || executing.value)
      const counts = await api<{
        active: number
        queued: number
        paused: boolean
        recent?: RunLabel[]
        run?: Sample
      }>('/monitor?counts=' + !sample + labelQuery.value, undefined, true, signal)
      if (request !== listing) return
      labels.value = counts.recent
      syncQueue(counts.active, counts.active > counts.queued, counts.run)
      paused.value = counts.paused
      lost.value = false
      return
    }
    const data = await api<History>('/runs?limit=25&offset=' + offset, undefined, true, signal)
    if (request !== listing || page.value !== offset) return
    labels.value = undefined
    runs.value = data.runs
    paused.value = data.paused
    total.value = data.total
    syncQueue(
      data.active ?? live.value.length,
      live.value.some((r) => r.status !== 'queued'),
    )
    lost.value = false
    if (!detail.value) return
    if (!key && data.runs.length) {
      const preferredId = preferred()
      key = data.runs.find((r) => r.id === preferredId)?.id || live.value[0]?.id || data.runs[0].id
    }
    const own = data.runs.find((r) => r.id === key)
    if (own?.directory && target.value?.id === own.id && !target.value.directory)
      target.value = { ...target.value, directory: own.directory }
    if (
      key &&
      !reading &&
      (!target.value ||
        force ||
        (!stream && (awaitingReport || !finished(target.value.status))) ||
        (own && finished(own.status) && own.seq !== target.value.seq))
    )
      await observe(key)
  } catch {
    if (request !== listing) return
    lost.value = true
    autoRetry()
  } finally {
    if (request === listing) {
      listing = undefined
      if (page.value !== offset) void refresh()
    }
  }
}
export async function observe(id: string, open = false) {
  if (open) panel.value = true
  closeStream()
  const turn = generation
  if (key !== id) {
    target.value = undefined
    points.value = []
    traces.value = emptyTraces()
    logs.value = []
  }
  key = id
  if (suspended || !detail.value) return
  const request = (reading = new AbortController())
  const signal = AbortSignal.any([request.signal, AbortSignal.timeout(20000)])
  const path = '/runs/' + id
  try {
    const row = await api<Run>(path, undefined, true, signal)
    if (turn !== generation) return
    const [log, history] = await Promise.all([
      api<EventPage>(
        path + '/events?compact=true&limit=120&before=' + (row.seq + 1),
        undefined,
        true,
        signal,
      ),
      readMetrics(row, signal),
    ])
    if (turn !== generation) return
    target.value = row
    points.value = history.points
    traces.value = history.traces
    logs.value = log.events
    rememberKey(row)
    lost.value = false
    awaitingReport = !finished(row.status)
    if (!awaitingReport) return
    const source = new EventSource('/api/v1' + path + '/stream?after=' + row.seq)
    stream = source
    source.onmessage = (e) => {
      if (turn !== generation || !target.value) return
      const batch = JSON.parse(e.data) as EventRow[]
      const next = applyEvents(target.value, batch, points.value)
      if (!next) {
        void observe(id)
        return
      }
      logs.value = [...logs.value, ...batch.filter((v) => v.seq > target.value!.seq)].slice(-120)
      points.value = next.points
      traces.value = appendTraces(traces.value, next.received)
      target.value = next.run
    }
    source.addEventListener('closing', () => {
      if (turn !== generation) return
      closeStream()
      lost.value = true
    })
    source.addEventListener('done', () => {
      if (turn !== generation) return
      void observe(id).then(() => refresh())
    })
    source.onerror = () => {
      if (turn !== generation) return
      closeStream()
      lost.value = true
      autoRetry()
    }
  } catch (e) {
    if (turn !== generation) return
    if (e instanceof ApiError && e.status === 404) {
      key = ''
      target.value = undefined
      notify(e)
    } else {
      lost.value = true
      autoRetry()
    }
  } finally {
    if (request === reading) reading = undefined
  }
}
export async function enqueue(approved = false, retry = false) {
  if (busy.value) return
  if (!canSubmit.value) {
    notify('服务缺少任务控制或事件接口，无法提交训练')
    return
  }
  const flow = checkedFlow.value
  const body = retry
    ? pending.value
    : check.value && flow
      ? {
          request_id: id(),
          check_id: check.value.id,
          target: flow.target,
          flow: engineFlow(flow, snapshot.value.capabilities),
          allow_download: approved,
        }
      : null
  if (!body) return
  busy.value = true
  issue.value = ''
  remember(body)
  try {
    const row = await api<Run>('/runs', body, true, AbortSignal.timeout(20000))
    remember(null)
    dismiss()
    panel.value = true
    tab.value = '指标'
    page.value = 0
    rememberKey(row)
    await observe(row.id)
    await refresh()
  } catch (e) {
    if (e instanceof ApiError && e.status < 500) remember(null)
    issue.value = e instanceof ApiError ? e.message : '提交结果未知。可用原编号重试，避免重复训练。'
    if (retry) notify(issue.value)
  } finally {
    busy.value = false
  }
}
export async function control(run: Run, action: 'cancel' | 'stop') {
  if (actionPending.value) return
  actionPending.value = true
  try {
    await api('/runs/' + run.id + '/control', { action }, true, AbortSignal.timeout(15000))
  } catch (e) {
    notify(e instanceof ApiError ? e : '未收到引擎确认，正在重新核对任务状态。')
  } finally {
    actionPending.value = false
    await refresh(true)
  }
}
export async function pause() {
  if (actionPending.value || !connected.value || lost.value) return
  actionPending.value = true
  try {
    const state = await api<{ paused: boolean }>(
      '/queue',
      { paused: !paused.value },
      true,
      AbortSignal.timeout(15000),
    )
    paused.value = state.paused
  } catch (e) {
    notify(e)
  } finally {
    actionPending.value = false
    void refresh()
  }
}
export function setPage(offset: number) {
  page.value = Math.max(0, offset)
  void refresh()
}
export function monitor() {
  let timer = 0
  // Refresh the queue while it is useful. Only visible detail views subscribe
  // to the event stream. The worker and its database cursor stay independent.
  function poll() {
    clearTimeout(timer)
    if (suspended) return
    if (connected.value) void refresh()
    else if (!online.value && key) void reconnect()
    timer = window.setTimeout(poll, activeCount.value || panelVisible.value ? 4000 : 15000)
  }
  // The task may have been started by another window while this one was
  // idle. Switch cadence as soon as the first active response arrives.
  const wake = watch(activeCount, (count, previous) => {
    if (!count || previous || panelVisible.value || suspended) return
    clearTimeout(timer)
    timer = window.setTimeout(poll, 4000)
  })
  const restore = watch([panel, () => doc.value.id], ([shown, docId], [, previous]) => {
    if (!shown || docId !== previous) expanded.value = false
    if (shown) reachedEnd.value = false
  })
  const stop = watch([connected, detail, labelQuery, panelVisible], ([ok, wanted]) => {
    cancelList()
    if (!ok || !wanted) closeStream()
    if (ok) poll()
  })
  const unlisten = watchVisibility((visible) => {
    suspended = !visible
    clearTimeout(timer)
    if (visible) poll()
    else {
      cancelList()
      closeStream()
    }
  })
  return () => {
    stop()
    restore()
    wake()
    unlisten()
    suspended = true
    clearTimeout(timer)
    cancelList()
    closeStream()
  }
}
