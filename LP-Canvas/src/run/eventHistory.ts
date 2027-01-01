import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef, watch } from 'vue'
import { api } from '../http'
import { waitForVisibility } from '../visibility'
import { logs, tab, target } from './state'
import { marker, type EventRecord, type Marker } from './curveEvents'
import type { Metric } from './curves'

type Jump = { id: string; step: number; seq: number; metric?: Metric }
let jump: Jump | undefined
export function locateEvent(destination: '日志' | '指标', item: Marker, metric?: Metric) {
  if (!target.value) return
  jump = { id: target.value.id, step: item.step, seq: item.seq, metric }
  tab.value = destination
}
export function takeJump(id: string) {
  const request = jump
  jump = undefined
  if (request?.id === id) return request
}

// The live log already receives every event. Fetch only ranges that fell
// outside that window on first display, reconnect or a large SSE batch.
export function useEventHistory(run: () => string, supported: () => boolean) {
  const events = shallowRef<Marker[]>([])
  const failed = ref(false)
  const pending = ref(0)
  const revision = ref(0)
  const retry = () => revision.value++
  const loading = computed(() => pending.value > 0)
  watch(
    [run, supported, revision],
    ([id, enabled], _, cleanup) => {
      const controller = new AbortController()
      const signal = controller.signal
      let through = 0
      pending.value = 0
      failed.value = false
      events.value = []
      async function gap(low: number, high: number) {
        if (!enabled) return
        pending.value++
        try {
          const past: Marker[] = []
          const base = '/runs/' + encodeURIComponent(id) + '/events?markers=true&limit=1000&after=' + low
          while (high > low + 1 && !signal.aborted) {
            if (document.hidden) await waitForVisibility(signal)
            const { events: rows } = await api<{ events: EventRecord[] }>(
              base + '&before=' + high,
              undefined,
              true,
              AbortSignal.any([signal, AbortSignal.timeout(15000)]),
            )
            if (signal.aborted || !rows.length) break
            if (!(rows[0].seq > low && rows[0].seq < high)) throw Error(tx('事件分页没有前进'))
            for (const row of rows) {
              const e = marker(row)
              if (e) past.push(e)
            }
            high = rows[0].seq
            if (rows.length < 1000) break
          }
          if (!signal.aborted && past.length)
            events.value = events.value.concat(past).sort((a, b) => a.seq - b.seq)
        } catch {
          if (!signal.aborted) failed.value = true
        } finally {
          if (!signal.aborted) pending.value--
        }
      }
      const stop = watch(
        logs,
        (rows) => {
          if (!rows.length || target.value?.id !== id) return
          if (rows[0].seq > through + 1) void gap(through, rows[0].seq)
          const fresh: Marker[] = []
          for (const row of rows) {
            if (row.seq <= through) continue
            const e = marker(row)
            if (e) fresh.push(e)
            through = row.seq
          }
          if (fresh.length) events.value = events.value.concat(fresh)
        },
        { immediate: true },
      )
      cleanup(() => {
        controller.abort()
        stop()
      })
    },
    { immediate: true },
  )
  return { events, failed, loading, retry }
}
