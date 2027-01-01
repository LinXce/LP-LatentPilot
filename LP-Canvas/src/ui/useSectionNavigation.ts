import { computed, nextTick, ref, useTemplateRef, watch, type Ref } from 'vue'
import { focusParameter } from '../flow/fieldIssues'
import { parameterPages } from '../flow/parameterSearch'
import { motion } from '../theme'
import { visibleSectionIndex } from './useBranchSettings'

interface Position {
  page: number
  active: string
  top: number
  directory: number
  directed: boolean
}

// Pagination and scrolling belong to the current editor, never to the saved graph.
export function useSectionNavigation<T extends { node: { id: string }; visible: readonly unknown[] }>(
  filtered: Readonly<Ref<T[]>>,
  search: Ref<string>,
  mode: Readonly<Ref<string>>,
  includeOthers: Readonly<Ref<boolean>>,
) {
  const panel = useTemplateRef<HTMLElement>('panel')
  const directory = useTemplateRef<HTMLElement>('directory')
  const active = ref('')
  const page = ref(0)
  const searching = computed(() => !!search.value.trim())
  const pages = computed(() => parameterPages(filtered.value, searching.value))
  const pageCount = computed(() => pages.value.length)
  const display = computed(() => pages.value[page.value] ?? [])

  // Several short sections may share the same scroll limit. Keep the link
  // the user picked highlighted until they start scrolling themselves.
  let directed = false
  function resumeTracking() {
    directed = false
  }
  function scroll() {
    const root = panel.value
    if (directed || !root || root.scrollHeight <= root.clientHeight) return
    const index = visibleSectionIndex(root, '.training-section')
    const id = display.value[index]?.node.id
    if (id) active.value = id
  }
  let saved: Position | undefined
  let restore: Position | undefined
  function position(at?: Position) {
    directed = at?.directed ?? false
    const section = at && display.value.find((entry) => entry.node.id === at.active)
    active.value = (section ?? display.value[0])?.node.id ?? ''
    if (panel.value) panel.value.scrollTop = at?.top ?? 0
    if (directory.value) directory.value.scrollTop = at?.directory ?? 0
  }
  function leaveSearch() {
    saved = restore = undefined
    search.value = ''
  }
  function reset() {
    leaveSearch()
    page.value = 0
    position()
  }
  // Capture the original page before filtering can shorten it. Restore only
  // when clearing the query in the same scope. Explicit jumps take precedence.
  watch(
    [mode, search, includeOthers],
    ([m, q, scope], [prior, text, oldScope]) => {
      restore = undefined
      if (m !== prior || scope !== oldScope) saved = undefined
      else if (!text.trim() && q.trim()) {
        saved = {
          page: page.value,
          active: active.value,
          top: panel.value?.scrollTop ?? 0,
          directory: directory.value?.scrollTop ?? 0,
          directed,
        }
      } else if (!q.trim()) {
        restore = saved
        saved = undefined
      }
      page.value = restore ? Math.min(restore.page, pageCount.value - 1) : 0
    },
    { flush: 'sync' },
  )
  watch(pageCount, (pages) => {
    if (page.value >= pages) page.value = pages - 1
  })
  watch(
    [mode, search, includeOthers, page],
    () => {
      position(restore)
      restore = undefined
    },
    { flush: 'post' },
  )
  watch(
    display,
    (entries) => {
      if (!entries.some((e) => e.node.id === active.value)) active.value = entries[0]?.node.id ?? ''
    },
    { immediate: true },
  )
  watch(
    active,
    () => directory.value?.querySelector('[aria-current="true"]')?.scrollIntoView({ block: 'nearest' }),
    { flush: 'post' },
  )

  async function locate(id: string, key = '', instant = false) {
    const to = pages.value.findIndex((group) => group.some((row) => row.node.id === id))
    if (to < 0) return
    const switching = page.value !== to
    page.value = to
    await nextTick()
    const root = panel.value,
      card = root?.querySelector<HTMLElement>(`.training-section[data-section="${CSS.escape(id)}"]`)
    if (!root || !card) return
    const control = key
      ? [...card.querySelectorAll<HTMLElement>('[data-parameter]')].find(
          (item) => item.dataset.parameter === key,
        )
      : undefined
    const item = control ?? card
    const top = root.scrollTop + item.getBoundingClientRect().top - root.getBoundingClientRect().top - 13
    directed = true
    root.scrollTo({ top, behavior: motion.value && !switching && !instant ? 'smooth' : 'instant' })
    active.value = id
    if (control) focusParameter(control, id, key)
  }
  return { active, page, pageCount, display, reset, leaveSearch, locate, resumeTracking, scroll }
}
