import { useTemplateRef, watch, type Ref, type WatchSource } from 'vue'
import { moveMenuFocus } from './menuNavigation'
import { useFindShortcut } from './useFindShortcut'

// Move focus without fetching previews or recording a visit. Buttons keep
// their native Enter/Space actions. Only the list itself should scroll.
export function useSearchList(query: Ref<string>, selection?: WatchSource, active?: () => boolean) {
  const searchField = useTemplateRef<HTMLInputElement>('searchField')
  const resultsList = useTemplateRef<HTMLElement>('resultsList')
  useFindShortcut(searchField, active)
  function clear() {
    query.value = ''
    searchField.value?.focus()
  }
  function navigate(event: KeyboardEvent) {
    if (event.defaultPrevented || event.isComposing || event.keyCode === 229) return
    if (event.target === searchField.value && event.key === 'Escape' && query.value) {
      event.preventDefault()
      event.stopPropagation()
      clear()
      return
    }
    const host = resultsList.value
    if (!host || (event.target !== searchField.value && !host.contains(event.target as Node))) return
    moveMenuFocus(event, host, 'button:enabled', searchField.value ?? undefined)
  }
  function reveal() {
    const host = resultsList.value
    const row = host?.querySelector('button:is([aria-current="true"], [aria-pressed="true"])')
    if (!host || !row || !host.clientWidth || !host.clientHeight) return
    // scrollIntoView would also move the surrounding form or page.
    const outer = host.getBoundingClientRect(),
      box = row.getBoundingClientRect()
    const delta = (start: number, length: number, view: number) =>
      start < 0 ? start : Math.max(0, start + length - view)
    const y = delta(box.top - outer.top - host.clientTop, box.height, host.clientHeight)
    const x = delta(box.left - outer.left - host.clientLeft, box.width, host.clientWidth)
    if (y) host.scrollTop += y
    if (x) host.scrollLeft += x
  }
  // Live queues may update while a different row is being inspected.
  // Only static shelves follow the current preview automatically.
  if (selection) watch([selection, resultsList], reveal, { flush: 'post' })
  return { clear, navigate, reveal, resultsList }
}
