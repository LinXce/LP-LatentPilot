import { onMounted, onScopeDispose, watch, type Ref } from 'vue'

// Keep the chosen row visible in its own scroller. scrollIntoView() would
// also move the whole form or page, particularly in a narrow desktop window.
export function useChoiceList(
  list: Ref<HTMLElement | undefined>,
  selected: Ref<number>,
  source: () => unknown,
) {
  function reveal() {
    const host = list.value
    const row = host?.children[selected.value]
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
