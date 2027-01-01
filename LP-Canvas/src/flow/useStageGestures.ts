import { onBeforeUnmount, onMounted, ref, shallowRef, watch, type Ref } from 'vue'
import { specs } from '../client'
import { frameTask } from '../frame'
import { commitPositions } from './detailLayout'
import { finishDraftInput } from './draftInput'
import { copy, doc, edit, paste, readonly, select, selected, selectionEdge, view, wire } from './editor'
import { zoomView } from './stageView'
import { touchPair } from '../viewport'
import type { Block, Pin, Point, View } from './types'
import type { useStageProjection } from './useStageProjection'
import type { useStageViewport } from './useStageViewport'
import { height, socketY, width } from './visual'

interface Surface {
  el: Readonly<Ref<HTMLElement | null>>
  scene: ReturnType<typeof useStageProjection>
  navigation: ReturnType<typeof useStageViewport>
  byId: Readonly<Ref<Map<string, Block>>>
  staging: Ref<Map<string, Block>>
  pin: Ref<Pin | undefined>
  pointer: Ref<Point | undefined>
  menu: (p: Point, origin: Pin) => void
  dismissPopup: () => void
}

export function useStageGestures({
  el,
  scene,
  navigation,
  byId,
  staging,
  pin,
  pointer,
  menu,
  dismissPopup,
}: Surface) {
  const { selectedNodes, members, visible, sharedInputs, items } = scene
  const { local, world, interrupt } = navigation
  const box = shallowRef<{ x: number; y: number; w: number; h: number }>()
  const pinOf = (el: Element | null, e: PointerEvent): Pin | undefined => {
    const data = el?.closest<HTMLElement>('[data-pin]')?.dataset
    if (data) return { node: data.owner!, side: data.side as Pin['side'], id: data.pin! }
    if (!scene.dense.value) return
    // During pointer capture a compact card may not have received pointerenter.
    const p = world(local(e))
    for (const n of visible.value) {
      if (p.y < n.y - 13 || p.y > n.y + height(n) + 13) continue
      const side = Math.abs(p.x - n.x) < 14 ? 'in' : Math.abs(p.x - n.x - width(n)) < 14 ? 'out' : null
      if (!side) continue
      const spec = specs.value[n.kind]
      const slots = (side === 'in' ? spec?.inputs : spec?.outputs) ?? []
      // The folded task's first regular input is only 3 px from the shared one.
      if (
        side === 'in' &&
        sharedInputs.value.has(n.id) &&
        slots.some((s) => s.id === 'value') &&
        Math.abs(p.y - n.y - socketY(n, side, 0, 'value')) < 13
      )
        return { node: n.id, side, id: 'value' }
      let nearest = 13
      let s
      for (const [i, slot] of slots.entries()) {
        if (side === 'in' && slot.id === 'value') continue
        const distance = Math.abs(p.y - n.y - socketY(n, side, i, slot.id))
        if (distance < nearest) {
          nearest = distance
          s = slot
        }
      }
      if (s) return { node: n.id, side, id: s.id }
    }
  }
  const tool = ref<'pan' | 'select'>('pan')
  type Gesture = {
    type: 'pan' | 'nodes' | 'select' | 'wire'
    pointer: number
    start: Point
    client: Point
    offset: Point
    keys: Set<string>
    moved: boolean
    duplicate: boolean
  }
  let drag: Gesture | undefined
  const touches = new Map<number, PointerEvent>()
  let pinch: { initial: View; distance: number; midpoint: Point } | undefined
  const pair = () => touchPair(touches, local)
  // Never commit an old preview to a changed workflow or a different selection.
  watch(
    [doc, readonly],
    () => {
      if (drag || pin.value || pinch) cancel()
    },
    { flush: 'sync' },
  )
  watch(
    selected,
    () => {
      if (drag?.type === 'nodes') cancel()
    },
    { flush: 'sync' },
  )
  function start(e: PointerEvent) {
    if (
      touches.size >= 2 ||
      (e.target as Element).closest(
        'input,select,textarea,button:not([data-pin]):not([data-cluster]),.hud,.port-menu,.inline,.nodrag',
      ) ||
      e.button > 1
    )
      return
    // pointerdown precedes the previous field's native blur. Commit its edit
    // before starting a gesture so it is included in the move or duplicate.
    interrupt()
    preview.cancel()
    finishDraftInput()
    dismissPopup()
    const p = local(e)
    touches.set(e.pointerId, e)
    // Don't capture clicks on cards until they move. Capturing earlier eats dblclick.
    if (
      touches.size > 1 ||
      !(e.target as Element).closest('[data-node]') ||
      (e.target as Element).closest('[data-pin]')
    )
      el.value!.setPointerCapture(e.pointerId)
    if (touches.size > 1) {
      drag = undefined
      if (staging.value.size) staging.value = new Map()
      box.value = pin.value = pointer.value = undefined
      const first = touches.keys().next().value!
      el.value!.setPointerCapture(first)
      pinch = { initial: view.value, ...pair() }
      return
    }
    const target = e.target as Element
    const n = target.closest<HTMLElement>('[data-node]')?.dataset.node
    const port = pinOf(target, e),
      edge = target.closest<SVGElement>('[data-edge]')?.dataset.edge
    const group = target.closest<HTMLElement>('[data-cluster]')?.dataset.cluster
    const multi = e.ctrlKey || e.metaKey || e.shiftKey
    let type: Gesture['type'] = 'pan'
    if (e.button === 1) {
      pin.value = undefined
    } else if (port && !readonly.value) {
      if (pin.value) {
        if (port.node !== pin.value.node || port.id !== pin.value.id) wire(pin.value, port)
        pin.value = undefined
        pointer.value = undefined
        return
      }
      pin.value = port
      pointer.value = world(p)
      type = 'wire'
    } else if (edge) {
      select('')
      selectionEdge.value = edge
      return
    } else if (group) {
      pin.value = undefined
      selectionEdge.value = ''
      const keys = doc.value.nodes.filter((item) => item.group === group).map((item) => item.id)
      const chosen = new Set(selected.value)
      if (multi) {
        const remove = keys.every((key) => chosen.has(key))
        for (const k of keys)
          if (remove) chosen.delete(k)
          else chosen.add(k)
        selected.value = [...chosen]
      } else if (!keys.every((key) => chosen.has(key))) selected.value = keys
      if (!readonly.value) type = 'nodes'
    } else if (n) {
      pin.value = undefined
      if (!selected.value.includes(n) || multi) select(n, multi)
      // Keep a multi-selection draggable. The inspector follows the pressed
      // card even when another member (such as the save node) was added last.
      else if (selected.value.at(-1) !== n) selected.value = [...selected.value.filter((id) => id !== n), n]
      if (!readonly.value && selected.value.includes(n)) type = 'nodes'
    } else {
      pin.value = undefined
      if (!multi) select('')
      if (multi || tool.value === 'select') type = 'select'
    }
    begin(type, e, p)
  }
  function begin(type: Gesture['type'], e: PointerEvent, p: Point) {
    drag = {
      type,
      pointer: e.pointerId,
      client: { x: e.clientX, y: e.clientY },
      start: p,
      offset: view.value,
      keys: type === 'nodes' || type === 'select' ? selectedNodes(selected.value) : new Set(),
      moved: false,
      duplicate: type === 'nodes' && e.altKey,
    }
  }
  function threshold(e: PointerEvent) {
    if (!drag || drag.moved || drag.pointer !== e.pointerId) return
    if (Math.hypot(e.clientX - drag.client.x, e.clientY - drag.client.y) < 4) return
    drag.moved = true
    // Capture synchronously, before the pointer can leave the stage between frames.
    if (e.buttons && !el.value!.hasPointerCapture(e.pointerId)) el.value!.setPointerCapture(e.pointerId)
  }

  const preview = frameTask<PointerEvent>(render)
  function move(e: PointerEvent) {
    // Merely passing over the stage shouldn't force a layout read.
    if (!drag && !pin.value && !pinch) return
    if (pinch) {
      if (touches.size !== 2 || !touches.has(e.pointerId)) return
      touches.set(e.pointerId, e)
    } else if (drag) {
      if (drag.pointer !== e.pointerId) return
      touches.set(e.pointerId, e)
      threshold(e)
      if (!drag.moved && !pin.value) return
    }
    preview.schedule(e)
  }
  function render(e: PointerEvent) {
    if (pinch && touches.size === 2) {
      const { distance, midpoint } = pair()
      if (!pinch.distance) pinch = { initial: view.value, distance, midpoint }
      else if (distance)
        view.value = zoomView(pinch.initial, distance / pinch.distance, pinch.midpoint, midpoint)
      return
    }
    const p = local(e)
    if (pin.value) pointer.value = world(p)
    if (!drag || !drag.moved || drag.pointer !== e.pointerId) return
    const dx = p.x - drag.start.x,
      dy = p.y - drag.start.y
    if (drag.type === 'pan') view.value = { ...view.value, x: dx + drag.offset.x, y: dy + drag.offset.y }
    if (drag.type === 'nodes') {
      const x = Math.round(dx / view.value.zoom),
        y = Math.round(dy / view.value.zoom)
      // Crossing the drag threshold then returning to the start is not an edit.
      if (x === 0 && y === 0) {
        if (staging.value.size) staging.value = new Map()
        return
      }
      const next = new Map<string, Block>()
      for (const key of drag.keys) {
        const n = byId.value.get(key)
        if (n)
          next.set(key, {
            ...n,
            x: n.x + x,
            y: n.y + y,
          })
      }
      staging.value = next
    }
    if (drag.type === 'select')
      box.value = {
        x: Math.min(p.x, drag.start.x),
        y: Math.min(p.y, drag.start.y),
        w: Math.abs(dx),
        h: Math.abs(dy),
      }
  }
  function end(e: PointerEvent) {
    if (!touches.has(e.pointerId)) return
    if (pinch && touches.size === 2) {
      touches.set(e.pointerId, e)
      preview.cancel()
      render(e)
      touches.delete(e.pointerId)
      pinch = undefined
      // Continue from the surviving contact without moving a node, changing
      // the selection or jumping to the original two-finger midpoint.
      const remaining = touches.values().next().value!
      if (remaining.pointerType === 'touch') begin('pan', remaining, local(remaining))
      return
    }
    touches.delete(e.pointerId)
    if (!drag || e.pointerId !== drag.pointer) return
    // The release may be the only event at the final coordinates. Don't wait
    // for rAF or let a late preview overwrite the committed result.
    preview.cancel()
    threshold(e)
    if (drag.moved) render(e)
    const d = drag
    drag = undefined
    if (d.type === 'nodes' && staging.value.size) {
      const positions = staging.value
      staging.value = new Map()
      if (readonly.value || positions.size !== d.keys.size) return
      if (d.duplicate) {
        const placed = positions.values().next().value!
        const original = byId.value.get(placed.id)
        if (!original) return
        copy()
        paste({ x: placed.x - original.x, y: placed.y - original.y })
      } else edit({ nodes: commitPositions(doc.value.nodes, positions) })
    }
    if (d.type === 'wire' && pin.value && d.moved) {
      const target = pinOf(document.elementFromPoint(e.clientX, e.clientY), e)
      if (target) wire(pin.value, target)
      else menu(local(e), pin.value)
      pin.value = undefined
      pointer.value = undefined
    }
    if (d.type === 'select' && box.value) {
      selectionEdge.value = ''
      const b = box.value,
        tl = world(b),
        br = world({ x: b.x + b.w, y: b.y + b.h })
      selected.value = items.value
        .filter(
          (n) =>
            d.keys.has(n.id) ||
            (n.x < br.x && n.y < br.y && n.x + width(n) > tl.x && n.y + height(n) > tl.y),
        )
        .flatMap(members)
      box.value = undefined
    }
  }
  function cancel() {
    drag = pinch = undefined
    preview.cancel()
    if (staging.value.size) staging.value = new Map()
    dismissPopup()
    pin.value = pointer.value = box.value = undefined
    const stage = el.value
    for (const id of touches.keys()) if (stage?.hasPointerCapture(id)) stage.releasePointerCapture(id)
    touches.clear()
  }
  function lost(e: PointerEvent) {
    // lostpointercapture bubbles from controls which own their own gestures.
    if (e.target === el.value && touches.has(e.pointerId)) cancel()
  }
  function outside(e: PointerEvent) {
    if (touches.has(e.pointerId) && !el.value?.contains(e.target as Node)) cancel()
  }
  function blur() {
    if (touches.size || pin.value) cancel()
  }
  onMounted(() => {
    window.addEventListener('pointerup', outside)
    window.addEventListener('pointercancel', outside)
    window.addEventListener('blur', blur)
  })
  onBeforeUnmount(() => {
    window.removeEventListener('pointerup', outside)
    window.removeEventListener('pointercancel', outside)
    window.removeEventListener('blur', blur)
    cancel()
  })
  return { box, tool, start, move, end, cancel, lost, busy: () => !!(drag || pinch || pin.value) }
}
