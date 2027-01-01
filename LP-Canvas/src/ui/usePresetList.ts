import { tx } from '../i18n/core.ts'
import { ref, shallowRef, watch, onBeforeUnmount, type Ref } from 'vue'
import { api, specs } from '../client'
import { errorMessage } from '../format'
import { readWorkflow } from '../flow/graph'
import type { Workflow } from '../flow/types'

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
  let listToken = 0,
    entryToken = 0,
    timer = 0
  function reset() {
    ++entryToken
    error.value = ''
    chosen.value = undefined
    flow.value = undefined
    confirming.value = false
  }
  async function page(offset = 0, focus = '') {
    window.clearTimeout(timer)
    if (!enabled.value) return
    const token = ++listToken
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
      const data = await api<Results>('/library?' + query)
      if (token !== listToken) return
      if (!data.items.length && offset && data.total) return void page(Math.max(0, offset - data.limit))
      result.value = data
      if (data.items.length) void choose(data.items.find((item) => item.id === focus) ?? data.items[0])
    } catch (e) {
      if (token === listToken) {
        result.value = undefined
        error.value = errorMessage(e)
      }
    } finally {
      if (token === listToken) loading.value = false
    }
  }
  watch(
    [search, sort, kind],
    () => {
      window.clearTimeout(timer)
      ++listToken
      reset()
      loading.value = true
      timer = window.setTimeout(() => void page(), 160)
    },
    { flush: 'sync' },
  )
  onBeforeUnmount(() => {
    window.clearTimeout(timer)
    ++listToken
    ++entryToken
  })
  async function choose(item: Item) {
    reset()
    const token = ++entryToken
    chosen.value = item
    try {
      const entry = await api<Item & { kind: string; payload: Workflow }>('/library/' + item.id)
      if (token !== entryToken) return
      if (entry.kind !== 'preset' || entry.revision !== item.revision)
        throw Error(tx('预设已更改，请刷新后再试'))
      const w = readWorkflow(JSON.stringify(entry.payload))
      if (!w.nodes.length || w.nodes.some((n) => specs.value[n.kind]?.version !== n.version))
        throw Error(tx('请更新不兼容的节点版本'))
      if (target && (w.nodes.length !== 1 || w.nodes[0].kind !== target)) throw Error(tx('节点类型不匹配'))
      flow.value = w
    } catch (e) {
      if (token === entryToken) error.value = errorMessage(e)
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
        ++listToken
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
  return {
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
