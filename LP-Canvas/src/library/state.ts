import { dateFormatter, tx, messageMap } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { computed, shallowRef, ref, watch, onScopeDispose, type Ref } from 'vue'
import { api, online, snapshot, updateRoots, toast } from '../client'
import type { Params, Workflow } from '../flow/types'
import { display } from '../flow/labels'
import type { Collection } from './collections'
import type { PresetKind } from './bindings'
import { libraryPageSize, useLibraryOrder } from './order'

export type Kind = PresetKind | 'workflow'
export const titles = messageMap({ model: '模型', dataset: '数据集', workflow: '工作流' })
export const opened = shallowRef<{ kind: Kind; host?: string; page?: boolean; versions?: string }>()
export const available = computed(
  () => online.value && snapshot.value.capabilities.features.includes('library'),
)
export const supportsSets = computed(
  () => available.value && snapshot.value.capabilities.features.includes('library_sets'),
)
export const supportsPairs = computed(
  () => supportsSets.value && snapshot.value.capabilities.features.includes('slider_pairs'),
)
export const canOrder = computed(
  () => available.value && snapshot.value.capabilities.features.includes('library_sort'),
)
export const canPreviewDataset = computed(
  () => available.value && snapshot.value.capabilities.features.includes('dataset_gallery'),
)
export const canVersion = computed(
  () => available.value && snapshot.value.capabilities.features.includes('workflow_versions'),
)
export const pageBusy = ref(false)
export const resourcePage = computed(() => (opened.value?.page ? opened.value.kind : undefined))
export function manage(kind: Kind) {
  toast.value = ''
  opened.value = { kind, page: true }
}
export function showLibrary(kind: Kind, host?: string) {
  opened.value = { kind, host }
}
export type Summary = {
  id: string
  kind: Kind
  name: string
  revision: number
  updated: number
  accessed?: number | null
  initial?: string
  info: Record<string, number | string | boolean>
}
export type Item = Summary & {
  payload: Params | Workflow
  collection?: Collection
  issues: { index?: number; field: string; ref: string; message: string }[]
}
export type Draft = {
  name: string
  kind: Kind
  payload: Params | Workflow
  id?: string
  revision?: number
  updating?: boolean
  saveAs?: boolean
  notice?: string
  onStored?: (row: Summary) => void
  collection?: Collection
  active?: number
}
export function details(row: Summary) {
  const i = row.info
  if (row.kind === 'model')
    return tx(
      '{0} · {1}{2} 条路径',
      display(i.base_model),
      Number(i.groups) > 1 ? tx('{0} 组 · ', i.groups) : '',
      i.paths,
    )
  if (row.kind === 'dataset' && i.paired) return tx('配对图片 · Slider LoRA')
  if (row.kind === 'dataset' && Number(i.groups) > 1)
    return tx(
      '{0} 个数据集{1}',
      i.groups,
      Number(i.validation_count) ? tx(' · {0} 个仅用于验证', i.validation_count) : '',
    )
  if (row.kind === 'dataset')
    return (
      display(i.caption_format) +
      (i.recursive ? tx(' · 包含子目录') : '') +
      (i.validation_only ? tx(' · 仅用于验证') : '')
    )
  const folder = typeof i.file === 'string' ? i.file.slice(0, i.file.lastIndexOf('/') + 1) : ''
  return tx('{0} 个节点 · {1} 个训练目标', (folder ? folder.slice(0, -1) + ' · ' : '') + i.nodes, i.targets)
}
export const dateLabel = dateFormatter({
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
})
export { errorMessage as message }
export async function fetchItem(id: string, signal?: AbortSignal) {
  return api<Item>('/library/' + id, undefined, true, signal)
}

// An immediately reopened list or a quick switch to "recent" must include
// the previous selection, even if the view that started it has been closed.
const visits = new Map<Promise<number | undefined>, Kind>()
export function visit(row: Summary) {
  if (!canOrder.value) return Promise.resolve(undefined)
  const operation = recordVisit(row)
  visits.set(operation, row.kind)
  void operation.finally(() => visits.delete(operation))
  return operation
}
async function recordVisit(row: Summary) {
  try {
    const stamp = await api<{ accessed: number }>(
      '/library/visit',
      { id: row.id, revision: row.revision },
      true,
      AbortSignal.timeout(5000),
    )
    return stamp.accessed
  } catch {
    // A failed usage update must not invalidate a successful edit or open.
    return
  }
}
export function useRecords(kind: Ref<Kind>, preview = true, pairsOnly = false, initial = '') {
  const { order, sortBy } = useLibraryOrder(kind, canOrder)
  const query = ref(''),
    offset = ref(0),
    total = ref(0),
    limit = ref(libraryPageSize)
  const list = shallowRef<Summary[]>([]),
    selected = shallowRef<Item>()
  const error = ref(''),
    loading = ref(false),
    active = ref('')
  // A stale response from a different tab/search must never be applied to a target.
  let sequence = 0,
    timer = 0
  let recordOnLoad = false
  let visiting = -1
  let controller: AbortController | undefined
  function begin() {
    controller = new AbortController()
    return AbortSignal.any([controller.signal, AbortSignal.timeout(15000)])
  }
  function stop() {
    controller?.abort()
    clearTimeout(timer)
    sequence++
  }
  onScopeDispose(stop)
  // Clicking the current preview records access without resetting its path
  // group, gallery or scroll position. Apply still re-reads and checks revision.
  function noteAccess(record: Item) {
    const request = sequence
    if (!canOrder.value || visiting === request) return
    visiting = request
    void visit(record).then((at) => {
      if (visiting === request) visiting = -1
      if (!at || request !== sequence || selected.value !== record) return
      // Keep the row under the pointer until refresh or navigation.
      list.value = list.value.map((item) => (item.id === record.id ? { ...item, accessed: at } : item))
    })
  }
  async function select(key: string, explicit = false) {
    if (key && key === active.value && !error.value) {
      if (loading.value) {
        recordOnLoad ||= explicit
        return
      }
      if (selected.value?.id === key) {
        if (explicit) noteAccess(selected.value)
        return
      }
    }
    stop()
    const request = sequence
    recordOnLoad = explicit
    error.value = ''
    active.value = key
    selected.value = undefined
    loading.value = !!key
    if (!key) return
    try {
      const record = await fetchItem(key, begin())
      if (request !== sequence) return
      selected.value = record
      // The automatic first-row preview must never count as an access.
      if (recordOnLoad) noteAccess(record)
    } catch (e) {
      if (request === sequence) error.value = errorMessage(e)
    } finally {
      if (request === sequence) loading.value = false
    }
  }
  async function load(start = 0, prefer = '', refresh = false) {
    stop()
    const request = sequence
    error.value = ''
    selected.value = undefined
    active.value = ''
    if (!available.value) {
      list.value = []
      loading.value = false
      return
    }
    loading.value = true
    try {
      const params = new URLSearchParams({ kind: kind.value, q: query.value.trim(), offset: String(start) })
      if (pairsOnly && kind.value === 'dataset') params.set('paired', 'true')
      if (canOrder.value) {
        const [sort, direction] = order.value.split(':')
        params.set('sort', sort)
        params.set('direction', direction)
        if (prefer) params.set('focus', prefer)
      }
      if (visits.size && order.value.startsWith('accessed:')) {
        const pending = [...visits.keys()].filter((op) => visits.get(op) === kind.value)
        await Promise.all(pending)
        if (request !== sequence) return
      }
      const [page] = await Promise.all([
        api<{ items: Summary[]; total: number; limit: number; offset?: number }>(
          '/library?' + params,
          undefined,
          true,
          begin(),
        ),
        refresh && preview ? updateRoots() : undefined,
      ])
      if (request !== sequence) return
      if (start && page.items.length === 0) {
        await load(0)
        return
      }
      list.value = page.items
      offset.value = page.offset ?? start
      total.value = page.total
      limit.value = page.limit
      if (preview) await select(page.items.find((row) => row.id === prefer)?.id ?? page.items[0]?.id ?? '')
      else loading.value = false
    } catch (e) {
      if (request === sequence) {
        error.value = errorMessage(e)
        list.value = []
        total.value = offset.value = 0
        loading.value = false
      }
    }
  }
  function reload(prefer = '') {
    query.value = ''
    return load(0, prefer, true)
  }
  watch(
    query,
    () => {
      stop()
      loading.value = true
      active.value = ''
      selected.value = undefined
      timer = window.setTimeout(() => load(), 170)
    },
    { flush: 'sync' },
  )
  watch(
    [kind, available, canOrder, order],
    ([next, online, sortable], [previous, wasOnline, wasSortable]) => {
      if (next === previous && online === wasOnline && sortable === wasSortable) {
        void load(0)
        return
      }
      total.value = 0
      list.value = []
      offset.value = 0
      void reload(initial)
      initial = ''
    },
    { immediate: true },
  )
  return {
    query,
    offset,
    total,
    limit,
    list,
    selected,
    active,
    error,
    loading,
    load,
    select,
    reload,
    order,
    sortBy,
  }
}
