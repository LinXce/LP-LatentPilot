import { computed, onMounted, onScopeDispose, ref, watch, type Ref } from 'vue'
import { resolved } from '../flow/resources'
import type { Entry } from './collections'

const normalize = (value: string) => value.normalize('NFKC').toLowerCase().replaceAll('\\', '/')
export function useChoiceFilter(getEntries: () => Entry[]) {
  const query = ref('')
  const choices = computed(() => {
    const words = normalize(query.value).trim().split(/\s+/).filter(Boolean)
    const rows = getEntries().map((entry, i) => ({ entry, i }))
    if (!words.length) return rows
    // A number in an unrelated path must not complete a partial group name.
    const matches = (value: string) => {
      const text = normalize(value)
      return words.every((word) => text.includes(word))
    }
    return rows.filter(({ entry }) => {
      if (matches(entry.name)) return true
      const paths = Object.entries(entry.params)
        .filter(
          ([key]) => ['data.directory', 'data.mask_directory'].includes(key) || key.startsWith('model.'),
        )
        .flatMap<unknown>(([, value]) => (Array.isArray(value) ? value : [value]))
        .filter((value): value is string => typeof value === 'string' && value.startsWith('@'))
      return paths.some((path) => matches(resolved(path)))
    })
  })
  return { query, choices }
}

// Keep the chosen row visible in its own scroller. scrollIntoView() would
// also move the whole form or page, particularly in a narrow desktop window.
export function useChoiceList(
  list: Ref<HTMLElement | undefined>,
  selected: Ref<number>,
  source: () => unknown,
) {
  function reveal() {
    const host = list.value
    const row = host?.querySelector('button[aria-pressed="true"]')
    if (!host || !row || !host.clientWidth || !host.clientHeight) return
    const outer = host.getBoundingClientRect(),
      box = row.getBoundingClientRect()
    const y = box.top - outer.top - host.clientTop
    const x = box.left - outer.left - host.clientLeft
    const delta = (start: number, length: number, view: number) =>
      start < 0 ? start - 2 : Math.max(0, start + length - view + 2)
    host.scrollTop += delta(y, box.height, host.clientHeight)
    host.scrollLeft += delta(x, box.width, host.clientWidth)
  }
  let observer: ResizeObserver | undefined
  onMounted(() => {
    if (!list.value) return
    observer = new ResizeObserver(reveal)
    observer.observe(list.value)
    reveal()
  })
  watch([selected, source], reveal, { flush: 'post' })
  onScopeDispose(() => observer?.disconnect())
}
