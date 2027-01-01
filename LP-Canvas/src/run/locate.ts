import { ref } from 'vue'
import { api } from '../http'
import { notify } from '../notifications'
import { snapshot } from '../client'
import { activeCount, panel, tab, target, lost } from './state'
import { observe, refresh, connected } from './monitor'
import type { History } from './protocol'
import { reportTab } from './queueHints'

export const locating = ref(false)
async function locateKey(destination: 'head' | 'result') {
  if (snapshot.value.capabilities.features.includes('queue_management')) {
    const data = await api<History>(
      '/runs?managed=true&limit=1',
      undefined,
      true,
      AbortSignal.timeout(8000),
    )
    return destination === 'head' ? data.head?.id : (data.last_finished ?? data.runs[0]?.id)
  }
  if (destination === 'result')
    return (await api<History>('/runs?limit=1&offset=0', undefined, true, AbortSignal.timeout(8000)))
      .runs[0]?.id
  // The dispatcher serves the oldest unfinished entry, which may be many
  // history pages away. Read one row on demand, and retry once if it moved.
  let offset = Math.max(0, activeCount.value - 1)
  for (let i = 0; i < 2; i++) {
    const data = await api<History>(
      '/runs?active=true&limit=1&offset=' + offset,
      undefined,
      true,
      AbortSignal.timeout(8000),
    )
    if (!data.total) return
    if (offset === data.total - 1) return data.runs[0]?.id
    offset = data.total - 1
  }
}
export async function locateRun(destination: 'head' | 'result', id?: string) {
  if (locating.value) return
  if (lost.value || !connected.value) {
    panel.value = true
    void refresh(true)
    return
  }
  const visible = panel.value
  const selected = target.value?.id
  locating.value = true
  try {
    const key = id ?? (await locateKey(destination))
    if (panel.value !== visible || target.value?.id !== selected) return
    if (!key) {
      panel.value = true
      void refresh(true)
      return
    }
    tab.value = '指标'
    await observe(key, true)
    const row = target.value
    if (!lost.value && row?.id === key && panel.value && tab.value === '指标')
      tab.value = reportTab(row.status)
  } catch (error) {
    notify(error)
  } finally {
    locating.value = false
  }
}
