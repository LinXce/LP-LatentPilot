import { errorMessage } from '../format'
import { computed, onScopeDispose, ref, shallowRef, watch, type Ref } from 'vue'
import { api, snapshot } from '../client'
import { suffix } from '../flow/resources'

type Entry = { name: string; ref: string; folder: boolean }
type Page = { entries: Entry[]; total: number }
export const pageSize = 200

export function usePathListing(field: () => string, busy: Ref<boolean>, err: Ref<string>) {
  const extended = computed(() => snapshot.value.capabilities.features.includes('browse_filter'))
  const current = ref(''),
    filter = ref(''),
    offset = ref(0),
    count = ref(0)
  const direction = ref<'asc' | 'desc'>('asc'),
    filtering = ref(false)
  const entries = shallowRef<Entry[]>([])
  const shown = computed(() => {
    if (extended.value) return entries.value
    const extension = suffix(field()),
      key = filter.value.trim().toLowerCase()
    return entries.value.filter(
      (e) =>
        (e.folder || (extension && e.name.toLowerCase().endsWith(extension))) &&
        e.name.toLowerCase().includes(key),
    )
  })
  let request: AbortController | undefined,
    timer = 0
  function cancel() {
    window.clearTimeout(timer)
    request?.abort()
    request = undefined
    filtering.value = false
  }
  function reset() {
    cancel()
    current.value = ''
    entries.value = []
    offset.value = count.value = 0
    filter.value = ''
  }
  onScopeDispose(cancel)
  async function load(value: string, start: number, search: boolean) {
    cancel()
    const controller = new AbortController()
    request = controller
    if (search) filtering.value = true
    else busy.value = true
    err.value = ''
    const same = value === current.value
    const params = new URLSearchParams({ ref: value, offset: String(start) })
    if (extended.value) {
      params.set('q', same ? filter.value.trim() : '')
      params.set('direction', direction.value)
      params.set('extension', suffix(field()) || 'dir')
    }
    try {
      const page = await api<Page>(
        '/resources/browse?' + params,
        undefined,
        true,
        AbortSignal.any([controller.signal, AbortSignal.timeout(15000)]),
      )
      if (controller !== request) return
      if (start && !page.entries.length) return await load(value, 0, search)
      if (!same || !extended.value) {
        current.value = ''
        filter.value = ''
      }
      current.value = value
      entries.value = page.entries
      offset.value = start
      count.value = page.total
    } catch (e) {
      if (controller !== request) return
      if (search) {
        entries.value = []
        offset.value = count.value = 0
      }
      err.value = errorMessage(e)
    } finally {
      if (controller === request) {
        if (!search) busy.value = false
        filtering.value = false
        request = undefined
      }
    }
  }
  async function go(value: string, start = 0) {
    if (busy.value) return
    if (!value) {
      err.value = ''
      reset()
      return
    }
    await load(value, start, false)
  }
  watch(
    filter,
    () => {
      if (!extended.value || !current.value || busy.value) return
      cancel()
      filtering.value = true
      timer = window.setTimeout(() => void load(current.value, 0, true), 170)
    },
    { flush: 'sync' },
  )
  function reverse() {
    if (!current.value || !extended.value || busy.value) return
    direction.value = direction.value === 'asc' ? 'desc' : 'asc'
    void load(current.value, 0, true)
  }
  return { current, filter, offset, count, direction, filtering, extended, shown, go, reverse, reset }
}
