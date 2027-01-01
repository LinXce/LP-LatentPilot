import { tx } from '../i18n/core.ts'
import { ref, shallowRef, watch, onBeforeUnmount, type Ref } from 'vue'
import { api, specs } from '../client'
import { errorMessage } from '../format'
import { readWorkflow } from '../flow/graph'
import type { Workflow } from '../flow/types'
import { useSearchList } from './useSearchList'

interface Item {
  id: string
  revision: number
  name: string
  updated: number
  accessed?: number
  info: { titles: string[]; node_kind: string; nodes: number; parameters: number }
}
interface Results {
  total: number
  offset: number
  limit: number
  items: Item[]
}

export function usePresetList(target?: string, enabled: Ref<boolean> = ref(true)) {
  const search = ref(''),
    sort = ref('accessed'),
    kind = ref(target ?? '')
  const result = shallowRef<Results>(),
    chosen = shallowRef<Item>(),
    flow = shallowRef<Workflow>()
  const error = ref(''),
    loading = ref(false),
    busy = ref(false),
    confirming = ref(false)
  let listRequest: AbortController | undefined
  let entryRequest: AbortController | undefined
  let timer = 0
  let disposed = false
  function read<T>(path: string, request: AbortController) {
    return api<T>(path, undefined, true, AbortSignal.any([request.signal, AbortSignal.timeout(15000)]))
  }
  function reset() {
    entryRequest?.abort()
    error.value = ''
    chosen.value = undefined
    flow.value = undefined
    confirming.value = false
  }
  async function page(offset = 0, focus = '') {
    window.clearTimeout(timer)
    if (!enabled.value || disposed) return
    listRequest?.abort()
    const request = (listRequest = new AbortController())
    reset()
    loading.value = true
    try {
      const query = new URLSearchParams({
        kind: 'preset',
        ...(focus ? { focus } : {}),
        node_kind: kind.value,
        q: search.value.trim(),
        sort: sort.value,
        offset: String(offset),
      })
      const data = await read<Results>('/library?' + query, request)
      if (request.signal.aborted) return
      if (!data.items.length && offset && data.total) {
        const last = Math.floor((data.total - 1) / data.limit) * data.limit
        return void page(Math.max(0, Math.min(offset - data.limit, last)))
      }
      result.value = data
      if (data.items.length) void choose(data.items.find((item) => item.id === focus) ?? data.items[0])
    } catch (e) {
      if (!request.signal.aborted) {
        result.value = undefined
        error.value = errorMessage(e)
      }
    } finally {
      if (!request.signal.aborted) loading.value = false
    }
  }
  watch(
    [search, sort, kind],
    () => {
      window.clearTimeout(timer)
      listRequest?.abort()
      reset()
      loading.value = enabled.value
      if (!loading.value) return
      timer = window.setTimeout(() => void page(), 160)
    },
    { flush: 'sync' },
  )
  onBeforeUnmount(() => {
    disposed = true
    window.clearTimeout(timer)
    listRequest?.abort()
    entryRequest?.abort()
  })
  async function choose(item: Item) {
    // Re-selecting a preview must keep the user's checkbox and negative
    // prompt choices. Explicit refresh goes through page() and resets first.
    if (chosen.value === item && !error.value) {
      confirming.value = false
      return
    }
    reset()
    const request = (entryRequest = new AbortController())
    chosen.value = item
    try {
      const entry = await read<Item & { kind: string; payload: Workflow }>('/library/' + item.id, request)
      if (request.signal.aborted) return
      if (entry.kind !== 'preset' || entry.revision !== item.revision)
        throw Error(tx('预设已更改，请刷新后再试'))
      const w = readWorkflow(JSON.stringify(entry.payload))
      if (!w.nodes.length || w.nodes.some((n) => specs.value[n.kind]?.version !== n.version))
        throw Error(tx('请更新不兼容的节点版本'))
      if (target && (w.nodes.length !== 1 || w.nodes[0].kind !== target)) throw Error(tx('节点类型不匹配'))
      flow.value = w
    } catch (e) {
      if (!request.signal.aborted) error.value = errorMessage(e)
    }
  }
  const binding = (item: Item) => ({ id: item.id, revision: item.revision })
  async function remove() {
    if (!chosen.value || busy.value) return
    if (!confirming.value) {
      confirming.value = true
      return
    }
    busy.value = true
    try {
      await api('/library/remove', binding(chosen.value))
      await page(result.value?.offset ?? 0)
    } catch (e) {
      error.value = errorMessage(e)
    } finally {
      busy.value = false
    }
  }

  watch(
    enabled,
    (available) => {
      if (available) void page()
      else {
        listRequest?.abort()
        window.clearTimeout(timer)
        result.value = undefined
        loading.value = false
        reset()
      }
    },
    { immediate: true },
  )
  function reveal(id: string) {
    search.value = ''
    void page(0, id)
  }
  const { navigate } = useSearchList(search, chosen)
  return {
    navigate,
    search,
    sort,
    kind,
    result,
    chosen,
    flow,
    error,
    loading,
    busy,
    confirming,
    page,
    choose,
    remove,
    binding,
    reveal,
  }
}
