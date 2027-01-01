import { computed, shallowRef, ref, watch, onScopeDispose, type Ref } from 'vue'
import { api, online, snapshot, updateRoots, toast } from '../client'
import type { Params, Workflow } from '../flow/types'
import { display } from '../flow/labels'
import type { Collection } from './collections'
import type { PresetKind } from './bindings'

export type Kind = PresetKind | 'workflow'
export const titles = { model: '模型', dataset: '数据集', workflow: '工作流' }
export const opened = shallowRef<{ kind: Kind; host?: string; page?: boolean }>()
export const available = computed(
  () => online.value && snapshot.value.capabilities.features.includes('library'),
)
export const supportsSets = computed(
  () => available.value && snapshot.value.capabilities.features.includes('library_sets'),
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
  collection?: Collection
  active?: number
}
export function details(row: Summary) {
  const i = row.info
  if (row.kind === 'model')
    return (
      display(i.base_model) +
      ' · ' +
      (Number(i.groups) > 1 ? i.groups + ' 组 · ' : '') +
      i.paths +
      ' 条路径'
    )
  if (row.kind === 'dataset' && Number(i.groups) > 1)
    return (
      i.groups +
      ' 个子集 · ' +
      (Number(i.groups) - Number(i.validation_count)) +
      ' 训练 / ' +
      i.validation_count +
      ' 验证'
    )
  if (row.kind === 'dataset')
    return display(i.caption_format) + (i.validation_only ? ' · 验证集' : ' · 重复 ' + i.repeats + ' 次')
  return i.nodes + ' 个节点 · ' + i.targets + ' 个训练目标'
}
export const dateLabel = new Intl.DateTimeFormat('zh-CN', {
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
})
export const message = (err: unknown) => (err instanceof Error ? err.message : String(err))
export async function fetchItem(id: string) {
  return api<Item>('/library/' + id)
}
export function useRecords(kind: Ref<Kind>) {
  const query = ref(''),
    offset = ref(0),
    total = ref(0),
    limit = ref(50)
  const list = shallowRef<Summary[]>([]),
    selected = shallowRef<Item>()
  const error = ref(''),
    loading = ref(false),
    active = ref('')
  // A stale response from a different tab/search must never be applied to a target.
  let sequence = 0,
    timer = 0
  function stop() {
    clearTimeout(timer)
    sequence++
  }
  onScopeDispose(stop)
  async function select(key: string) {
    stop()
    const request = sequence
    error.value = ''
    active.value = key
    selected.value = undefined
    loading.value = !!key
    if (!key) return
    try {
      const record = await fetchItem(key)
      if (request === sequence) selected.value = record
    } catch (e) {
      if (request === sequence) error.value = message(e)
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
      const [page] = await Promise.all([
        api<{ items: Summary[]; total: number; limit: number }>('/library?' + params),
        refresh ? updateRoots() : undefined,
      ])
      if (request !== sequence) return
      if (start && page.items.length === 0) {
        await load(0)
        return
      }
      list.value = page.items
      offset.value = start
      total.value = page.total
      limit.value = page.limit
      await select(page.items.find((row) => row.id === prefer)?.id ?? page.items[0]?.id ?? '')
    } catch (e) {
      if (request === sequence) {
        error.value = message(e)
        list.value = []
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
    [kind, available],
    () => {
      total.value = 0
      list.value = []
      offset.value = 0
      void reload()
    },
    { immediate: true },
  )
  return { query, offset, total, limit, list, selected, active, error, loading, load, select, reload }
}
