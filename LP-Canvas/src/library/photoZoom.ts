import { computed, onScopeDispose, ref, shallowRef, watch, type Ref } from 'vue'
import { frameTask } from '../frame'
import { touchPair } from '../viewport'
import { useViewportMotion } from '../useViewportMotion'
import type { Point, View } from '../flow/types'
import { limitPhoto, zoomPhoto } from './photoView'

type Cursor = Pick<MouseEvent, 'clientX' | 'clientY'>
const fitted: View = { x: 0, y: 0, zoom: 1 }

function local(e: Cursor, r: DOMRect) {
  return { x: e.clientX - r.left - r.width / 2, y: e.clientY - r.top - r.height / 2 }
}

export function usePhotoZoom(viewport: Ref<HTMLDivElement | undefined>) {
  const view = shallowRef(fitted)
  const ratio = ref(0)
  const ready = computed(() => ratio.value > 0)
  const factor = computed(() => view.value.zoom)
  const transform = computed(() => {
    const { x, y, zoom } = view.value
    return `translate(${x}px,${y}px) scale(${zoom})`
  })
  const navigation = useViewportMotion(viewport, view, (from, e, bounds) => {
    const unit = e.deltaMode === 0 ? 1 : e.deltaMode === 1 ? 20 : 300
    return zoomPhoto(from, Math.exp(-e.deltaY * unit * 0.002), ratio.value, bounds(), local(e, bounds()))
  })
  function wheel(e: WheelEvent) {
    if (ready.value && !touches.size) navigation.wheel(e)
  }
  function zoom(by: number, at?: MouseEvent) {
    if (!viewport.value || !ready.value) return
    stopDrag()
    const r = viewport.value.getBoundingClientRect()
    const anchor = at ? local(at, r) : fitted
    navigation.navigate((v) => zoomPhoto(v, by, ratio.value, r, anchor))
  }
  function reset() {
    stopDrag()
    navigation.navigate(() => fitted)
  }
  function clear() {
    stopDrag()
    navigation.cancel()
    view.value = fitted
    ratio.value = 0
  }
  function loaded(event: Event) {
    const image = event.currentTarget as HTMLImageElement
    if (image.naturalHeight && viewport.value?.contains(image))
      ratio.value = image.naturalWidth / image.naturalHeight
  }

  const touches = new Map<number, PointerEvent>()
  let start: { view: View; midpoint: Point; distance: number } | undefined
  function position(r: DOMRect) {
    if (touches.size === 2) return touchPair(touches, (p) => local(p, r))
    return { midpoint: local(touches.values().next().value!, r), distance: 0 }
  }
  function rebase() {
    start =
      touches.size && viewport.value
        ? { view: view.value, ...position(viewport.value.getBoundingClientRect()) }
        : undefined
  }
  const drag = frameTask(() => {
    if (!start || !viewport.value) return
    const r = viewport.value.getBoundingClientRect()
    const { distance, midpoint } = position(r)
    if (touches.size === 2 && !start.distance) return rebase()
    const scale = distance && start.distance ? distance / start.distance : 1
    view.value = zoomPhoto(start.view, scale, ratio.value, r, start.midpoint, midpoint)
  })
  function begin(e: PointerEvent) {
    if (!ready.value || !viewport.value || e.button !== 0 || touches.size >= 2) return
    if (e.pointerType !== 'touch' && !e.isPrimary) return
    navigation.interrupt()
    if (e.pointerType !== 'touch' && factor.value <= 1) return
    drag.flush()
    viewport.value.setPointerCapture(e.pointerId)
    touches.set(e.pointerId, e)
    rebase()
  }
  function move(e: PointerEvent) {
    if (!touches.has(e.pointerId)) return
    touches.set(e.pointerId, e)
    drag.schedule()
  }
  function end(e: PointerEvent) {
    if (!touches.has(e.pointerId)) return
    if (e.type === 'pointerup') move(e)
    drag.flush()
    touches.delete(e.pointerId)
    rebase()
  }
  function stopDrag() {
    drag.cancel()
    start = undefined
    const host = viewport.value
    for (const id of touches.keys()) if (host?.hasPointerCapture(id)) host.releasePointerCapture(id)
    touches.clear()
  }

  watch(viewport, (host, _, cleanup) => {
    if (!host) return
    const observer = new ResizeObserver(([entry]) => {
      if (!ready.value) return
      navigation.interrupt()
      view.value = limitPhoto(view.value, ratio.value, entry.contentRect)
      rebase()
    })
    observer.observe(host)
    cleanup(() => observer.disconnect())
  })
  window.addEventListener('blur', stopDrag)
  onScopeDispose(() => {
    window.removeEventListener('blur', stopDrag)
    stopDrag()
  })
  return { ready, factor, transform, reset, clear, loaded, zoom, wheel, begin, move, end }
}
