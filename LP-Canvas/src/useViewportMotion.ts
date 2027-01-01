import { onScopeDispose, type Ref, type ShallowRef } from 'vue'
import { frameTask } from './frame'
import type { View } from './flow/types'
import { motion } from './theme'
import { betweenViews } from './viewport'

type Surface = Readonly<Ref<HTMLElement | null | undefined>>
type WheelChange = (v: View, e: WheelEvent, bounds: () => DOMRect) => View

export function useViewportMotion(
  el: Surface,
  view: ShallowRef<View>,
  changeWheel: WheelChange,
  animate = () => true,
) {
  // Wheel events carry deltas. Accumulate *all* of them, even if the cursor
  // crosses several anchors within one frame. Read the stage origin at most once.
  let batch: { base: View; next: View; rect?: DOMRect } | undefined
  const scroll = frameTask(() => {
    const pending = batch
    batch = undefined
    if (pending && pending.base === view.value) view.value = pending.next
  })

  function wheel(e: WheelEvent) {
    if (!el.value) return
    stopTween()
    if (batch?.base !== view.value) batch = { base: view.value, next: view.value }
    const change = batch
    change.next = changeWheel(change.next, e, () => (change.rect ??= el.value!.getBoundingClientRect()))
    scroll.schedule()
  }
  // Only explicit toolbar/keyboard navigation interpolates. Direct manipulation
  // is 1:1 and can interrupt navigation without an old frame snapping it back.
  let frame: number | undefined
  let goal: View | undefined
  function stopTween() {
    if (frame !== undefined) cancelAnimationFrame(frame)
    frame = goal = undefined
  }
  function interrupt() {
    scroll.flush()
    stopTween()
  }
  function navigate(project: (from: View) => View) {
    scroll.flush()
    const end = project(goal ?? view.value)
    stopTween()
    let last = view.value
    const start = last
    if (end === start || (end.zoom === start.zoom && end.x === start.x && end.y === start.y)) return
    if (!motion.value || document.hidden || !animate()) {
      view.value = end
      return
    }
    goal = end
    const began = performance.now()
    function tick(now: number) {
      if (view.value !== last) return stopTween()
      last = betweenViews(start, end, !motion.value || document.hidden ? 1 : (now - began) / 170)
      view.value = last
      if (last !== end) frame = requestAnimationFrame(tick)
      else stopTween()
    }
    frame = requestAnimationFrame(tick)
  }

  function cancel() {
    scroll.cancel()
    batch = undefined
    stopTween()
  }
  onScopeDispose(cancel)
  return { wheel, navigate, interrupt, cancel }
}
