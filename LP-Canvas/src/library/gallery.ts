import { messageMap } from '../i18n/core.ts'
import { computed, onScopeDispose, ref, shallowReactive, shallowRef, watch, type Ref } from 'vue'
import { api } from '../http'
import type { Params } from '../flow/types'
import { message } from './state'
import { galleryPayload } from './subsets'

export const filters = messageMap({
  all: '全部',
  paired: '有标签',
  missing: '缺标签',
  conflict: '同名冲突',
  fixed: '固定提示词',
})
export const issues = messageMap({
  review: '需查看',
  unreadable: '图片异常',
  bad_caption: '标签异常',
  duplicate: '重复图片',
  small: '短边偏小',
  wide: '比例偏长',
})
type Issue = keyof typeof issues
export type Filter = keyof typeof filters | Issue
export type Photo = {
  id: number
  name: string
  state: Exclude<keyof typeof filters, 'all'>
  issues?: Exclude<Issue, 'review'>[]
  peer?: { name: string; count: number } | null
}
export type Page = {
  key: string
  items: Photo[]
  offset: number
  limit: number
  total: number
  counts: Record<Filter, number>
  skipped: number
  quality?: { sizes: number[]; tags: [string, number][]; limited: boolean }
}
export type Thumb =
  | { url: string; width: number; height: number; error?: never }
  | { error: string; url?: never; width?: never; height?: never }
export const sourceOf = (key: string, id: number) => '/library/gallery/' + key + '/' + id

export function useGallery(settings: () => Params | undefined) {
  const page = shallowRef<Page>()
  const index = ref(0)
  const current = computed(() => page.value?.items[index.value])
  const position = computed(() => (page.value?.offset ?? 0) + index.value + 1)
  const query = ref('')
  const state = ref<Filter>('all')
  const busy = ref(false)
  const error = ref('')
  const viewer = ref(false)
  const requestBody = computed(() => {
    const params = settings()
    return params && galleryPayload(params)
  })
  let controller: AbortController | undefined
  let timer: ReturnType<typeof setTimeout> | undefined

  function cancel() {
    controller?.abort()
    clearTimeout(timer)
  }
  onScopeDispose(cancel)

  async function load(offset = 0, last = false, preserve = false) {
    cancel()
    if (!requestBody.value) return
    controller = new AbortController()
    const { signal } = controller
    busy.value = true
    error.value = ''
    try {
      const path = '/library/gallery'
      const search = new URLSearchParams({
        offset: String(offset),
        q: query.value.trim(),
        state: state.value,
      })
      const data = page.value
        ? await api<Page>(path + '/' + page.value.key + '?' + search, undefined, true, signal)
        : await api<Page>(path, { payload: requestBody.value }, true, signal)
      if (signal.aborted) return
      page.value = data
      if (!preserve || !current.value) index.value = last ? data.items.length - 1 : 0
      if (!current.value) viewer.value = false
    } catch (e) {
      if (!signal.aborted) {
        error.value = message(e)
        viewer.value = false
      }
    } finally {
      if (!signal.aborted) busy.value = false
    }
  }

  function refresh() {
    cancel()
    viewer.value = false
    index.value = 0
    query.value = ''
    state.value = 'all'
    page.value = undefined
    busy.value = false
    error.value = ''
    void load()
  }
  // Other fields may change on the same node without invalidating the index.
  watch(() => JSON.stringify(requestBody.value), refresh, { immediate: true })
  watch(query, () => {
    if (!page.value) return
    cancel()
    busy.value = true
    timer = setTimeout(() => void load(), 180)
  })
  function filter(value: Filter) {
    state.value = value
    void load()
  }
  function flip(step: number, last = false) {
    if (!page.value || busy.value) return
    const offset = page.value.offset + step * page.value.limit
    if (offset >= 0 && offset < page.value.total) return load(offset, last)
  }
  function step(by: -1 | 1) {
    if (busy.value || !current.value) return
    if (page.value?.items[index.value + by]) index.value += by
    else flip(by, by < 0)
  }
  function checked() {
    if (page.value && !page.value.quality && !busy.value) void load(page.value.offset, false, true)
  }
  return {
    page,
    current,
    position,
    index,
    query,
    state,
    busy,
    error,
    viewer,
    refresh,
    filter,
    flip,
    step,
    checked,
  }
}

// One shared limit for the shelf and its nested draft. Stop scheduling stale
// rows immediately. Drain the few reads already sent: cancelling them cannot
// stop Pillow, and abruptly closing local HTTP sockets can reset Windows I/O.
const readers = new Set<() => void>()
const pending = new Map<string, Promise<Thumb>>()
function thumbnail(url: string) {
  const prior = pending.get(url)
  if (prior) return prior
  if (pending.size >= 3) return
  const request = api<Thumb>(url).catch((e): Thumb => ({ error: message(e) }))
  pending.set(url, request)
  void request.finally(() => {
    pending.delete(url)
    for (const read of readers) read()
  })
  return request
}
export function useThumbnails(
  grid: Ref<HTMLElement | undefined>,
  page: Ref<Page | undefined>,
  selected: Ref<Photo | undefined>,
) {
  const thumbs = shallowReactive(new Map<number, Thumb>())
  watch(
    [grid, page],
    ([root, data], [, previous], cleanup) => {
      if (!root || !data || previous?.key !== data.key) thumbs.clear()
      if (!root || !data) return
      const retained = new Set(data.items.map((entry) => entry.id))
      for (const id of thumbs.keys()) if (!retained.has(id)) thumbs.delete(id)
      const samePhotos =
        previous?.key === data.key &&
        previous.items.length === data.items.length &&
        previous.items.every((photo, i) => photo.id === data.items[i].id)
      if (!samePhotos) root.scrollTop = 0
      const visible = new Set<number>()
      const loading = new Set<number>()
      function pump() {
        if (!readers.has(pump) || !data || data !== page.value) return
        const priority = selected.value?.id
        const ids = priority === undefined || !retained.has(priority) ? visible : [priority, ...visible]
        for (const id of ids) {
          if (thumbs.has(id) || loading.has(id)) continue
          const request = thumbnail(sourceOf(data.key, id) + '/thumb')
          if (!request) continue
          loading.add(id)
          void request.then((result) => {
            loading.delete(id)
            if (readers.has(pump) && page.value === data) thumbs.set(id, result)
          })
        }
      }
      const observer = new IntersectionObserver(
        (records) => {
          for (const record of records) {
            const id = Number((record.target as HTMLElement).dataset.photo)
            if (record.isIntersecting) visible.add(id)
            else visible.delete(id)
          }
          pump()
        },
        { root, rootMargin: '90px' },
      )
      root.querySelectorAll('[data-photo]').forEach((item) => observer.observe(item))
      readers.add(pump)
      const stop = watch(selected, pump, { immediate: true })
      cleanup(() => {
        stop()
        observer.disconnect()
        readers.delete(pump)
      })
    },
    { flush: 'post' },
  )
  return thumbs
}
