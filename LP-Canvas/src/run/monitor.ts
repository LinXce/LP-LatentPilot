import { tx } from '../i18n/core.ts'
import { computed, shallowRef, watch } from 'vue'
import { watchVisibility } from '../visibility'
import { announce, noticeQuery, backgroundNotices, type Notices } from './completion'
import { api, ApiError, notify, online, reconnect, snapshot } from '../client'
import {
  finished,
  queuePageSize,
  logPageSize,
  readStreamBatch,
  type Run,
  type EventPage,
  type History,
} from './protocol'
import { readMetrics } from './curveHistory'
import type { Sample } from './queueHints'
import {
  activeCount,
  reviewingUpdate,
  panel,
  paused,
  expanded,
  editorVisible,
  executing,
  reachedEnd,
  labels,
  live,
  runs,
  historyRevision,
  queueHead,
  page,
  total,
  actionPending,
  lost,
  target,
  points,
  traces,
  logs,
  tab,
  syncQueue,
  clearObservation,
  hasEventWindow,
  receiveEvents,
  type RunLabel,
} from './state'

const storage = 'lp.canvas.observed'
export const connected = computed(
  () => online.value && snapshot.value.capabilities.features.includes('queue'),
)
// The panel supplies lazy selectors. Loading queue controls must never restore
// editor drafts or attach a pagehide handler, and hidden canvases need no scan.
type MonitorContext = {
  workflowId: () => string
  hasObservers: () => boolean
  showLabels: () => boolean
}
const context = shallowRef<MonitorContext>()
const panelVisible = computed(() => editorVisible.value && panel.value)
export const detail = computed(
  () => editorVisible.value && (panel.value || !!context.value?.hasObservers()),
)
const labelQuery = computed(() =>
  editorVisible.value && !detail.value && context.value?.showLabels()
    ? '&workflow=' + encodeURIComponent(context.value.workflowId())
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
  refreshPending = false,
  listing: AbortController | undefined,
  reading: AbortController | undefined
function cancelList() {
  refreshPending = false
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
  const turn = generation
  retryTimer = window.setTimeout(async () => {
    if (suspended || turn !== generation) return
    if (lost.value || !online.value) await reconnect()
    if (suspended) return
    // Reconnecting can outlive a task switch. Do not replace an already
    // healthy newer stream. A failed reconnect still needs another attempt.
    if (connected.value) {
      if (turn === generation) await refresh(true)
    } else if (key || panel.value) autoRetry()
  }, 2200)
}
export async function refresh(force = false) {
  if (suspended || !connected.value) return
  if (listing) {
    // A manual refresh or a control acknowledgement may postdate this poll.
    refreshPending ||= force
    return
  }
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
        notices?: Notices
      }>('/monitor?counts=' + !sample + labelQuery.value + noticeQuery(), undefined, true, signal)
      if (request !== listing) return
      announce(counts.notices, notify)
      labels.value = counts.recent
      syncQueue(counts.active, counts.active > counts.queued, counts.run)
      paused.value = counts.paused
      lost.value = false
      return
    }
    const data = await api<History>(
      '/runs?limit=' +
        queuePageSize +
        '&offset=' +
        offset +
        '&compact=true' +
        (snapshot.value.capabilities.features.includes('queue_management') ? '&managed=true' : '') +
        noticeQuery(),
      undefined,
      true,
      signal,
    )
    if (request !== listing || page.value !== offset) return
    const changed =
      data.history_revision !== undefined &&
      historyRevision.value !== undefined &&
      historyRevision.value !== data.history_revision
    historyRevision.value = data.history_revision
    if (changed && target.value && finished(target.value.status)) force = true
    if (offset && !data.runs.length && offset >= data.total) {
      page.value = Math.max(0, Math.floor((data.total - 1) / queuePageSize) * queuePageSize)
      refreshPending ||= force
      return
    }
    announce(data.notices, notify)
    labels.value = undefined
    queueHead.value = data.head?.id ?? ''
    runs.value = data.runs
    paused.value = data.paused
    total.value = data.total
    syncQueue(
      data.active ?? live.value.length,
      data.head ? data.head.status !== 'queued' : live.value.some((r) => r.status !== 'queued'),
    )
    lost.value = false
    if (!detail.value) return
    if (!key && data.runs.length) {
      const preferredId = preferred()
      key =
        data.runs.find((r) => r.id === preferredId)?.id ||
        queueHead.value ||
        live.value[0]?.id ||
        data.runs[0].id
    }
    const own = data.runs.find((r) => r.id === key)
    if (
      own?.annotation &&
      target.value?.id === own.id &&
      own.annotation.revision > (target.value.annotation?.revision ?? 0)
    )
      target.value = { ...target.value, annotation: own.annotation }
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
      const repeat = refreshPending
      refreshPending = false
      if (repeat || page.value !== offset) void refresh(repeat)
    }
  }
}
export async function observe(id: string, open = false) {
  if (open) panel.value = true
  closeStream()
  const turn = generation
  if (key !== id) clearObservation()
  key = id
  if (suspended || !detail.value) return
  const request = (reading = new AbortController())
  const signal = AbortSignal.any([request.signal, AbortSignal.timeout(20000)])
  const path = '/runs/' + id
  try {
    const row = await api<Run>(path, undefined, true, signal)
    if (turn !== generation) return
    if (!hasEventWindow(row)) {
      const [log, history] = await Promise.all([
        api<EventPage>(
          path + '/events?compact=true&limit=' + logPageSize + '&before=' + (row.seq + 1),
          undefined,
          true,
          signal,
        ),
        readMetrics(row, signal),
      ])
      if (turn !== generation) return
      points.value = history.points
      traces.value = history.traces
      logs.value = log.events
    }
    target.value = row
    rememberKey(row)
    lost.value = false
    awaitingReport = !finished(row.status)
    if (!awaitingReport) return
    const source = new EventSource('/api/v1' + path + '/stream?after=' + row.seq)
    stream = source
    function interrupted() {
      if (turn !== generation) return
      closeStream()
      lost.value = true
      autoRetry()
    }
    source.onerror = interrupted
    source.onmessage = (e) => {
      if (turn !== generation || !target.value) return
      const batch = readStreamBatch(e.data)
      if (!batch) return interrupted()
      if (!receiveEvents(batch)) void observe(id)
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
  } catch (e) {
    if (turn !== generation) return
    if (e instanceof ApiError && e.status === 404) {
      key = ''
      clearObservation()
      notify(e)
    } else {
      lost.value = true
      autoRetry()
    }
  } finally {
    if (request === reading) reading = undefined
  }
}

// Discard stale responses captured before the delete transaction. A running
// task always keeps its own stream and event cursor.
export function forgetDeleted(ids: Set<string>, revision: number) {
  cancelList()
  if (ids.has(key)) {
    closeStream()
    key = ''
    awaitingReport = false
    clearObservation()
  }
  if (ids.has(preferred())) {
    try {
      localStorage.removeItem(storage)
    } catch {
      // Storage is optional.
    }
  }
  runs.value = runs.value.filter((row) => !ids.has(row.id))
  labels.value = labels.value?.filter((row) => !ids.has(row.id))
  total.value = Math.max(0, total.value - ids.size)
  historyRevision.value = revision
  void refresh()
}

// Follow an accepted task even when the panel was hidden during submission.
export async function followSubmission(row: Run) {
  panel.value = true
  tab.value = '指标'
  page.value = 0
  rememberKey(row)
  await observe(row.id)
  await refresh()
}

export async function control(run: Run, action: 'cancel' | 'stop') {
  if (actionPending.value) return
  actionPending.value = true
  try {
    await api('/runs/' + run.id + '/control', { action }, true, AbortSignal.timeout(15000))
  } catch (e) {
    notify(e instanceof ApiError ? e : tx('未收到引擎确认，正在重新核对任务状态。'))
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
    // The in-flight list or compact poll can predate the queue write. Invalidate
    // it even on a timeout, then read back the authoritative state.
    cancelList()
    actionPending.value = false
    void refresh()
  }
}
export function setPage(offset: number) {
  page.value = Math.max(0, offset)
  void refresh()
}
export function monitor(workspace: MonitorContext) {
  const stopNotices = backgroundNotices(notify)
  context.value = workspace
  let timer = 0
  // Refresh the queue while it is useful. Only visible detail views subscribe
  // to the event stream. The worker and its database cursor stay independent.
  function poll() {
    clearTimeout(timer)
    if (suspended) return
    if (connected.value) void refresh()
    else if (!online.value && key) void reconnect()
    timer = window.setTimeout(
      poll,
      activeCount.value || panelVisible.value ? 4000 : reviewingUpdate.value ? 2000 : 15000,
    )
  }
  // The task may have been started by another window while this one was
  // idle. Switch cadence as soon as the first active response arrives.
  const wake = watch(activeCount, (count, previous) => {
    if (!count || previous || panelVisible.value || suspended) return
    clearTimeout(timer)
    timer = window.setTimeout(poll, 4000)
  })
  const restore = watch([panel, workspace.workflowId], ([shown, docId], [, previous]) => {
    if (!shown || docId !== previous) expanded.value = false
    if (shown) reachedEnd.value = false
  })
  const stop = watch([connected, detail, labelQuery, panelVisible, reviewingUpdate], ([ok, wanted]) => {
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
    stopNotices()
    stop()
    restore()
    wake()
    unlisten()
    suspended = true
    clearTimeout(timer)
    cancelList()
    closeStream()
    context.value = undefined
  }
}
