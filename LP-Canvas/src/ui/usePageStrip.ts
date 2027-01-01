import { onBeforeUnmount, onMounted, ref, useTemplateRef } from 'vue'
import { motion } from '../theme'

export function usePageStrip(dismiss: () => void) {
  const list = useTemplateRef<HTMLElement>('list')
  const previous = ref(false)
  const more = ref(false)
  function overflow() {
    const el = list.value
    if (!el) return
    // Measure the room the tabs would have without the two identical arrows
    // and their gaps. Otherwise the arrows keep themselves visible on resize.
    const arrow = el.previousElementSibling as HTMLElement | null
    const available = el.clientWidth + (arrow ? 2 * (el.offsetLeft - arrow.offsetLeft) : 0)
    const clipped = el.scrollWidth > available + 1
    previous.value = clipped && el.scrollLeft > 1
    more.value = clipped && el.scrollLeft + el.clientWidth < el.scrollWidth - 1
  }
  function reveal(focus = false) {
    const button = list.value?.querySelector<HTMLButtonElement>('[aria-selected=true]')
    if (focus) button?.focus({ preventScroll: true })
    button?.parentElement?.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'instant' })
    overflow()
  }
  function slide(direction: number) {
    const el = list.value
    if (!el) return
    el.scrollBy({
      left: direction * Math.max(136, el.clientWidth * 0.7),
      behavior: motion.value ? 'smooth' : 'instant',
    })
  }
  function scroll(e: WheelEvent) {
    const el = list.value
    if (e.ctrlKey || e.metaKey || !el || (!previous.value && !more.value)) return
    // A delayed scroll event from revealing a narrow tab can arrive after
    // its menu opened. Only a new user scroll should dismiss it.
    dismiss()
    const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY
    if (!delta) return
    e.preventDefault()
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? el.clientWidth : 1
    el.scrollBy({ left: delta * unit, behavior: 'instant' })
  }
  const observer = new ResizeObserver(() => reveal())
  onMounted(() => {
    observer.observe(list.value!)
    reveal()
  })
  onBeforeUnmount(() => observer.disconnect())
  return { previous, more, overflow, reveal, slide, scroll }
}
