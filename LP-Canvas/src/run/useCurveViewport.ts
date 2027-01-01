import { computed, onScopeDispose, ref, shallowRef, type Ref } from 'vue'
import { frameTask } from '../frame'
import { width, wheelWindow, windowAt, zoomAt, type Interval } from './curves'

type Drag = { target: SVGElement; id: number; x: number; start: number; width: number }
type Move = { target: SVGElement; x: number }

// Keep transient pointer and wheel state local to this plot. In particular a
// delayed frame from one metric must never zoom or label its replacement.
export function useCurveViewport(range: Readonly<Ref<Interval | undefined>>, clearMarker: () => void) {
  const x = ref<number>()
  const zoom = shallowRef<Interval>()
  const pinned = ref(false)
  const gesture = shallowRef<Drag>()
  const view = computed(() => {
    const full = range.value
    const part = zoom.value
    if (!part || !full) return full
    const length = part.end - part.start
    return windowAt(full, pinned.value ? full.end - length : part.start, length)
  })
  const span = computed(() => (view.value ? view.value.end - view.value.start : 0))

  let pending: { next: Interval; rect: DOMRect } | undefined
  const scroll = frameTask(() => {
    const change = pending
    pending = undefined
    if (change) apply(change.next)
  })
  function wheel(e: WheelEvent) {
    if (!range.value || !view.value || gesture.value || e.ctrlKey || e.metaKey) return
    const rect = pending?.rect ?? (e.currentTarget as SVGElement).getBoundingClientRect()
    const next = wheelWindow(range.value, pending?.next ?? view.value, e, rect)
    if (!next) return
    e.preventDefault()
    preview.cancel()
    pending = { next, rect }
    scroll.schedule()
  }
  function apply(next: Interval) {
    pending = undefined
    scroll.cancel()
    preview.cancel()
    x.value = undefined
    clearMarker()
    const full = range.value
    if (!full) return
    const part = windowAt(full, next.start, next.end - next.start)
    if (part.start === view.value?.start && part.end === view.value.end) return
    const all = part.start === full.start && part.end === full.end
    zoom.value = all ? undefined : part
    pinned.value = !all && part.end === full.end
  }
  function scale(factor: number) {
    scroll.flush()
    if (range.value && view.value) apply(zoomAt(range.value, view.value, factor, 0.5))
  }
  function pan(left: number) {
    if (range.value) apply(windowAt(range.value, left, span.value))
  }

  function start(e: PointerEvent) {
    if (!e.isPrimary || e.button !== 0) return
    scroll.flush()
    if (!zoom.value || !view.value) return
    const target = e.currentTarget as SVGElement
    const { width } = target.getBoundingClientRect()
    if (!width) return
    preview.cancel()
    target.setPointerCapture(e.pointerId)
    gesture.value = { target, id: e.pointerId, x: e.clientX, start: view.value.start, width }
    window.addEventListener('blur', endDrag)
    x.value = undefined
  }
  function moveTo({ target, x: clientX }: Move) {
    const drag = gesture.value
    if (drag) {
      pan(drag.start + ((drag.x - clientX) * span.value) / drag.width)
      return
    }
    const box = target.getBoundingClientRect()
    if (box.width) x.value = ((clientX - box.left) * width) / box.width
  }
  const preview = frameTask<Move>(moveTo)
  function cursor(e: PointerEvent) {
    if (gesture.value && gesture.value.id !== e.pointerId) return
    preview.schedule({ target: e.currentTarget as SVGElement, x: e.clientX })
  }
  function leave() {
    if (gesture.value) return
    preview.cancel()
    x.value = undefined
  }
  function endDrag() {
    const drag = gesture.value
    if (!drag) return
    preview.cancel()
    gesture.value = undefined
    window.removeEventListener('blur', endDrag)
    if (drag.target.hasPointerCapture(drag.id)) drag.target.releasePointerCapture(drag.id)
  }
  function finish(e: PointerEvent) {
    if (gesture.value?.id !== e.pointerId) return
    if (e.type === 'pointerup') moveTo({ target: gesture.value.target, x: e.clientX })
    endDrag()
  }
  function fit() {
    endDrag()
    leave()
    scroll.cancel()
    pending = undefined
    clearMarker()
    pinned.value = false
    zoom.value = undefined
  }
  onScopeDispose(fit)
  return {
    x,
    zoom,
    pinned,
    gesture,
    view,
    span,
    apply,
    fit,
    scale,
    pan,
    wheel,
    start,
    cursor,
    leave,
    finish,
  }
}
