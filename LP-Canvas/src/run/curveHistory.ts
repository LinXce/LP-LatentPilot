import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, watch } from 'vue'
import { api } from '../http'
import { waitForVisibility } from '../visibility'
import { metricEvidence, series, type Metric, type Reading } from './curves'
import type { Progress, Run } from './protocol'
import { historyWindow, metricWindowSize, type Traces } from './traces'

export async function readMetrics(row: Run, signal?: AbortSignal) {
  const page = await api<{ events: Progress[]; previous?: Partial<Traces> }>(
    '/runs/' +
      encodeURIComponent(row.id) +
      '/events?metrics=true&compact=true&limit=' +
      metricWindowSize +
      '&before=' +
      (row.seq + 1),
    undefined,
    true,
    signal,
  )
  return historyWindow(page)
}

// Only an open chart needs the full history. The live stream, log, layer detail
// and small canvas nodes can keep their short windows.
export function useCurveHistory(
  run: () => string | undefined,
  latest: () => Progress[],
  metric: () => Metric,
) {
  const past = shallowRef<Progress[]>([])
  const priorMetrics = shallowRef<Progress[]>([])
  let retired: Progress[] = []
  const loading = ref(false)
  const failed = ref(false)
  const revision = ref(0)
  const retry = () => revision.value++
  const full = computed(() => latest().length >= metricWindowSize)
  watch(
    [run, full, revision],
    async ([id, hasHistory], _, cleanup) => {
      const stop = new AbortController()
      cleanup(() => stop.abort())
      past.value = []
      priorMetrics.value = []
      retired = []
      failed.value = loading.value = false
      let before = latest()[0]?.seq ?? 0
      if (!id || !hasHistory || !before) return
      loading.value = true
      const pages: Progress[][] = []
      try {
        while (before > 1) {
          if (document.hidden) await waitForVisibility(stop.signal)
          if (stop.signal.aborted) break
          const path =
            '/runs/' +
            encodeURIComponent(id) +
            '/events?metrics=true&compact=true&curve=true&limit=' +
            metricWindowSize +
            '&before=' +
            before
          const { events } = await api<{ events: Progress[] }>(
            path,
            undefined,
            true,
            AbortSignal.any([stop.signal, AbortSignal.timeout(15000)]),
          )
          if (stop.signal.aborted || !events.length) break
          const cursor = events[0].seq
          if (!cursor || cursor >= before) throw Error(tx('曲线分页没有前进'))
          before = cursor
          pages.push(events)
          if (events.length < metricWindowSize) break
        }
      } catch {
        if (!stop.signal.aborted) failed.value = true
      } finally {
        if (!stop.signal.aborted) {
          past.value = pages.reverse().flat()
          priorMetrics.value = metricEvidence([...metricEvidence(past.value), ...priorMetrics.value])
          loading.value = false
        }
      }
    },
    { immediate: true },
  )
  watch([latest, run], ([now, id], [prior, old]) => {
    if (
      !id ||
      id !== old ||
      prior.length < metricWindowSize ||
      now.length < metricWindowSize ||
      prior[0].seq === now[0].seq
    )
      return
    const first = prior.findIndex((p) => p.seq === now[0].seq)
    if (first < 0) retry()
    else {
      const leaving = prior.slice(0, first)
      retired.push(...leaving)
      const evidence = metricEvidence(leaving)
      if (evidence.length) priorMetrics.value = metricEvidence([...priorMetrics.value, ...evidence])
      if (!loading.value && retired.length >= metricWindowSize) {
        past.value = past.value.concat(retired)
        retired = []
      }
    }
  })
  // Reuse the older projected values as the stream advances. A new step only
  // needs to transform the bounded live window and the unfinished page.
  const history = computed(() => series(past.value, metric()))
  const readings = computed<Reading[]>(() => {
    const tail = series(latest(), metric())
    if (!history.value.length && !retired.length) return tail
    return history.value.concat(series(retired, metric()), tail)
  })
  return { readings, loading, failed, retry, priorMetrics }
}
