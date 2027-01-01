import { tx } from '../i18n/core.ts'
import { computed, onScopeDispose, ref, shallowRef, watch, type Ref } from 'vue'
import { api, notify, online, snapshot } from '../client'
import type { PinnedRequest } from '../http'
import { errorMessage } from '../format'
import { finished, type Run } from './protocol'
import { actionPending, historyRevision, lost } from './state'

export const historyDeletion = computed(() =>
  snapshot.value.capabilities.features.includes('history_delete'),
)
type Scope = { all: true; search: string; starred: boolean; exclude: string[] }
export type HistoryRemoval = {
  ids: string[]
  selection: Scope | { ids: string[] }
}
export type RemovalPreview = {
  ids: string[]
  digest: string
  starred: number
  examples: Pick<Run, 'id' | 'name' | 'status' | 'created'>[]
}

export function oneRecord(id: string): HistoryRemoval {
  return { ids: [id], selection: { ids: [id] } }
}

export async function reviewDeletion(
  selection: HistoryRemoval['selection'],
  signal: AbortSignal,
  pinned?: PinnedRequest,
) {
  const url = '/runs/history/preview-delete'
  const limit = AbortSignal.any([signal, AbortSignal.timeout(20000)])
  const result = pinned
    ? await pinned<RemovalPreview>(url, selection, limit)
    : await api<RemovalPreview>(url, selection, true, limit)
  if (
    !Array.isArray(result?.ids) ||
    !result.ids.length ||
    result.ids.some((id) => typeof id !== 'string' || !/^[a-f0-9]{32}$/.test(id)) ||
    new Set(result.ids).size !== result.ids.length ||
    !/^[a-f0-9]{64}$/.test(result.digest) ||
    !Array.isArray(result.examples) ||
    !result.examples.length ||
    !Number.isInteger(result.starred) ||
    result.starred < 0 ||
    result.starred > result.ids.length
  )
    throw Error(tx('未收到完整的删除清单，请刷新重试。'))
  return result
}

export function useHistorySelection(
  mode: Ref<string>,
  query: Ref<string>,
  count: Ref<number>,
  confirm: (request: HistoryRemoval) => void,
) {
  const selecting = ref(false)
  const chosen = ref(new Set<string>())
  const all = shallowRef<Set<string>>()
  const reading = shallowRef<AbortController>()
  const locked = computed(() => !!reading.value || !online.value || lost.value || actionPending.value)
  const complete = computed(
    () =>
      chosen.value.size > 0 &&
      chosen.value.size === count.value &&
      (!all.value || all.value.size === count.value),
  )
  function clear() {
    reading.value?.abort()
    reading.value = undefined
    all.value = undefined
    chosen.value.clear()
  }
  function end() {
    clear()
    selecting.value = false
  }
  watch([mode, online, historyRevision, historyDeletion], end)
  watch(query, clear, { flush: 'sync' })
  onScopeDispose(clear)
  function toggle(row: Run) {
    if (!finished(row.status) || locked.value) return
    if (!chosen.value.delete(row.id)) {
      if (all.value && !all.value.has(row.id)) all.value = undefined
      chosen.value.add(row.id)
    }
  }
  const scope = (exclude: string[]): Scope => ({
    all: true,
    search: query.value.trim(),
    starred: mode.value === '收藏',
    exclude,
  })
  async function selectAll() {
    if (locked.value || !selecting.value || !count.value) return
    if (complete.value) {
      clear()
      return
    }
    const ctrl = (reading.value = new AbortController())
    try {
      // Select the entire matching set, never just the 25 rows on screen.
      const plan = await reviewDeletion(scope([]), ctrl.signal)
      if (ctrl.signal.aborted) return
      all.value = new Set(plan.ids)
      chosen.value = new Set(plan.ids)
    } catch (e) {
      if (!ctrl.signal.aborted) notify(errorMessage(e))
    } finally {
      if (reading.value === ctrl) reading.value = undefined
    }
  }
  function review() {
    if (locked.value || !chosen.value.size) return
    const ids = [...chosen.value]
    const selection = all.value ? scope([...all.value].filter((id) => !chosen.value.has(id))) : { ids }
    confirm({ ids, selection })
  }
  function shortcut(event: KeyboardEvent) {
    if (!selecting.value || event.target instanceof HTMLInputElement) return
    if (event.key === 'Escape') end()
    else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'a') {
      if (!complete.value) void selectAll()
    } else return
    event.preventDefault()
    event.stopPropagation()
  }
  return { selecting, chosen, complete, locked, reading, selectAll, end, toggle, review, shortcut }
}
