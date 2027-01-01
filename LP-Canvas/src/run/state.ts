import { computed, ref, shallowRef, watch } from 'vue'
import { appendTraces, emptyTraces, historyWindow, type Traces } from './traces'
import { api, ApiError, notify, online, reconnect, snapshot } from '../client'
import { checkedFlow, check, dismiss } from '../flow/preflight'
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

const storage = 'lp.canvas.observed'
const retryKey = 'lp.canvas.pending'
export const comparisonNode = ref('')
export const connected = computed(
  () => online.value && snapshot.value.capabilities.features.includes('queue'),
)
export const activeCount = ref(0)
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
export const panel = ref(false),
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
let key = '',
  generation = 0,
  stream: EventSource | undefined,
  retryTimer = 0,
  loading = false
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
function closeStream() {
  stream?.close()
  stream = undefined
  window.clearTimeout(retryTimer)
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
  if (retryTimer) window.clearTimeout(retryTimer)
  retryTimer = window.setTimeout(async () => {
    if (lost.value || !online.value) await reconnect()
    if (connected.value) await refresh(true)
    else if (key || panel.value) autoRetry()
  }, 2200)
}
export async function refresh(force = false) {
  if (loading || !connected.value) return
  loading = true
  const offset = page.value
  try {
    const data = await api<History>('/runs?limit=25&offset=' + offset)
    if (page.value !== offset) return
    runs.value = data.runs
    paused.value = data.paused
    total.value = data.total
    activeCount.value = data.active ?? live.value.length
    lost.value = false
    if (!key && data.runs.length) {
      const preferredId = preferred()
      key = data.runs.find((r) => r.id === preferredId)?.id || live.value[0]?.id || data.runs[0].id
    }
    const own = data.runs.find((r) => r.id === key)
    if (own?.directory && target.value?.id === own.id && !target.value.directory)
      target.value = { ...target.value, directory: own.directory }
    if (
      key &&
      (!target.value ||
        force ||
        (!stream && !finished(target.value.status)) ||
        (own && finished(own.status) && own.seq !== target.value.seq))
    )
      await observe(key)
  } catch {
    lost.value = true
    autoRetry()
  } finally {
    loading = false
    if (page.value !== offset) void refresh()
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
  const path = '/runs/' + id
  try {
    const row = await api<Run>(path)
    const [log, history] = await Promise.all([
      api<EventPage>(path + '/events?compact=true&limit=120&before=' + (row.seq + 1)),
      readMetrics(row),
    ])
    if (turn !== generation) return
    target.value = row
    points.value = history.points
    traces.value = history.traces
    logs.value = log.events
    rememberKey(row)
    lost.value = false
    if (finished(row.status)) return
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
          flow,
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
  actionPending.value = true
  try {
    await api('/runs/' + run.id + '/control', { action })
  } catch (e) {
    notify(e)
  } finally {
    actionPending.value = false
    await refresh(true)
  }
}
export async function pause() {
  try {
    paused.value = (await api<{ paused: boolean }>('/queue', { paused: !paused.value })).paused
  } catch (e) {
    notify(e)
  } finally {
    void refresh()
  }
}
export function setPage(offset: number) {
  page.value = Math.max(0, offset)
  void refresh()
}
export function monitor() {
  let timer = 0
  const stop = watch(
    connected,
    (ok) => {
      if (ok) void refresh(true)
      else closeStream()
    },
    { immediate: true },
  )
  const poll = () => {
    clearTimeout(timer)
    if (connected.value && !document.hidden) void refresh()
    else if (!online.value && key && !document.hidden) void reconnect()
    timer = window.setTimeout(poll, activeCount.value || panel.value ? 4000 : 15000)
  }
  document.addEventListener('visibilitychange', poll)
  poll()
  return () => {
    stop()
    clearTimeout(timer)
    document.removeEventListener('visibilitychange', poll)
    closeStream()
  }
}
