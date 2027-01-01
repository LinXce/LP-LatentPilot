import { computed, ref, watch, type Ref } from 'vue'

// A scale of one fits the image inside the stage. Clamp each axis separately,
// so portrait and panorama previews cannot be dragged entirely out of view.
export function usePhotoZoom(viewport: Ref<HTMLDivElement | undefined>) {
  const factor = ref(1)
  const ratio = ref(0)
  const ready = computed(() => ratio.value > 0)
  const x = ref(0)
  const y = ref(0)
  let drag: { id: number; dx: number; dy: number } | undefined
  function reset() {
    drag = undefined
    factor.value = 1
    x.value = y.value = 0
  }
  function clear() {
    reset()
    ratio.value = 0
  }
  function loaded(event: Event) {
    const image = event.currentTarget as HTMLImageElement
    ratio.value = image.naturalWidth / image.naturalHeight
  }
  function pan(left: number, top: number) {
    if (!viewport.value || !ready.value) return
    const { clientWidth: w, clientHeight: h } = viewport.value
    const fit = Math.min(w / ratio.value, h) * factor.value
    const limit = (pos: number, size: number) => {
      const edge = Math.max(size / 2, 0)
      return Math.min(edge, Math.max(-edge, pos))
    }
    x.value = limit(left, fit * ratio.value - w)
    y.value = limit(top, fit - h)
  }
  watch(viewport, (el, _, cleanup) => {
    if (!el) return
    const observer = new ResizeObserver(() => pan(x.value, y.value))
    observer.observe(el)
    cleanup(() => observer.disconnect())
  })
  function zoom(by: number, at?: MouseEvent) {
    if (!viewport.value || !ready.value) return
    const previous = factor.value
    const next = Math.min(8, Math.max(1, previous * by))
    if (next === 1) return reset()
    if (next === previous) return
    const rect = viewport.value.getBoundingClientRect()
    const cx = at ? at.clientX - rect.left - rect.width / 2 : 0
    const cy = at ? at.clientY - rect.top - rect.height / 2 : 0
    factor.value = next
    pan(cx + ((x.value - cx) * next) / previous, cy + ((y.value - cy) * next) / previous)
  }
  function wheel(e: WheelEvent) {
    const unit = e.deltaMode === 0 ? 1 : e.deltaMode === 1 ? 20 : 300
    zoom(Math.exp(-e.deltaY * unit * 0.002), e)
  }
  function begin(e: PointerEvent) {
    if (e.button !== 0 || !e.isPrimary || factor.value <= 1) return
    viewport.value?.setPointerCapture(e.pointerId)
    drag = { id: e.pointerId, dx: e.clientX - x.value, dy: e.clientY - y.value }
  }
  function move(e: PointerEvent) {
    if (drag?.id === e.pointerId) pan(e.clientX - drag.dx, e.clientY - drag.dy)
  }
  function end() {
    drag = undefined
  }
  const transform = computed(
    () => 'translate(' + x.value + 'px,' + y.value + 'px) scale(' + factor.value + ')',
  )
  return { ready, factor, transform, reset, clear, loaded, zoom, wheel, begin, move, end }
}
