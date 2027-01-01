import { onBeforeUnmount, onMounted, ref, watch, type Ref } from 'vue'
import { useViewportMotion } from '../useViewportMotion'
import { inWorld } from '../viewport'
import { doc, restoredView, view, viewport } from './editor'
import { wheelView, zoomView } from './stageView'
import type { Block, Point } from './types'
import { fit, resizedView } from './visual'

type Size = { w: number; h: number }

export function useStageViewport(
  el: Readonly<Ref<HTMLElement | null>>,
  size: Ref<Size>,
  items: Readonly<Ref<Block[]>>,
  resume: boolean,
) {
  const center = () => ({ x: size.value.w / 2, y: size.value.h / 2 })
  const world = (p: Point) => inWorld(view.value, p)
  function local(e: Pick<MouseEvent, 'clientX' | 'clientY'>) {
    const r = el.value!.getBoundingClientRect()
    return { x: e.clientX - r.left, y: e.clientY - r.top }
  }

  // A temporary hint lets Chromium rasterize the settled scale at full resolution.
  const zooming = ref(false)
  let settle = 0
  watch(
    () => view.value.zoom,
    () => {
      zooming.value = true
      window.clearTimeout(settle)
      settle = window.setTimeout(() => (zooming.value = false), 120)
    },
    { flush: 'sync' },
  )

  const {
    wheel: scroll,
    navigate,
    interrupt,
  } = useViewportMotion(
    el,
    view,
    (v, e, bounds) =>
      wheelView(
        v,
        e,
        () => {
          const r = bounds()
          return { x: e.clientX - r.left, y: e.clientY - r.top }
        },
        size.value.h,
      ),
    () => items.value.length <= 160,
  )
  function wheel(e: WheelEvent) {
    const target = e.target as Element
    if (target.closest('.port-menu, :is(select:open)')) return
    e.preventDefault()
    if (target.matches('input:focus,select:focus') && !e.ctrlKey) return
    scroll(e)
  }

  function zoomAt(ratio: number) {
    navigate((v) => zoomView(v, ratio, center()))
  }
  function actualSize() {
    navigate((v) => zoomView(v, 1 / v.zoom, center()))
  }
  function fitAll() {
    interrupt()
    if (el.value) resize()
    navigate(() => fit(items.value, size.value.w, size.value.h))
  }
  function resize() {
    if (!el.value) return
    const prev = size.value
    const w = el.value.clientWidth,
      h = el.value.clientHeight
    if (!w || !h || (prev.w === w && prev.h === h)) return
    interrupt()
    size.value = { w, h }
    const prior = viewport.value
    viewport.value = size.value
    if (!prev.w && resume) view.value = resizedView(items.value, view.value, prior, size.value)
    else if (!prev.w)
      view.value = doc.value.view ? restoredView(doc.value, size.value) : fit(items.value, w, h)
    else view.value = resizedView(items.value, view.value, prev, size.value)
  }
  const observer = new ResizeObserver(resize)
  onMounted(() => {
    resize()
    observer.observe(el.value!)
  })
  onBeforeUnmount(() => {
    window.clearTimeout(settle)
    observer.disconnect()
  })
  return { center, world, local, resize, fitAll, zoomAt, actualSize, zooming, wheel, interrupt }
}
