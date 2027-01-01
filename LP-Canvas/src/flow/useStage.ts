import { useTemplateRef, computed, onMounted, onUnmounted, shallowRef, watch, ref } from 'vue'
import { notify, specs } from '../client'
import {
  doc,
  edit,
  copy,
  paste,
  focus,
  readonly,
  selected,
  selectionEdge,
  select,
  view,
  wire,
  add,
  viewport,
  restoredView,
} from './editor'
import {
  bounds,
  color,
  curve,
  fit,
  resizedView,
  clamp,
  width,
  height,
  pinAt,
  layout,
  socketY,
} from './visual'
import { edgeKey } from './graph'
import { finishDraftInput } from './draftInput'
import { valueInputs } from './valuePorts'
import { useCardDetails } from './useCardDetails'
import { projectBundles, projectedItems } from './subflows'
import { cardScale } from './dimensions'
import { commitPositions } from './detailLayout'
import type { Block, Pin, Point } from './types'

export const addMenuSize = { width: 248, height: 366 }
export function useStage(resume = false) {
  const el = useTemplateRef<HTMLElement>('stage')
  const size = shallowRef({ w: 0, h: 0 })
  // Hysteresis prevents jitter from a precision trackpad at the boundary.
  const compact = computed<boolean>(
    (previous) => view.value.zoom < (previous === undefined ? 0.46 : previous ? 0.48 : 0.44),
  )
  const { displayed, byId, toggleDetails, previewRows, resizeRows } = useCardDetails(compact, size)
  const staging = shallowRef<Map<string, Block>>(new Map())
  function previewSize(id: string, size?: Pick<Block, 'card_width' | 'card_scale'>) {
    const node = byId.value.get(id)
    if (!node || !size || readonly.value) {
      if (staging.value.has(id)) staging.value = new Map()
      return
    }
    if (drag || pin.value) cancel()
    staging.value = new Map([[id, { ...node, ...size }]])
  }
  const moving = computed<Set<string>>((last) => {
    const map = staging.value
    if (last && map.size === last.size && [...last].every((k) => map.has(k))) return last
    return new Set(map.keys())
  })
  const bundles = computed(() =>
    projectBundles({ ...doc.value, nodes: displayed.value }, specs.value, readonly.value),
  )
  const items = computed(() => projectedItems(displayed.value, bundles.value, staging.value))
  function members(n: Block) {
    return bundles.value.members.get(n.id)?.nodes.map((m) => m.id) ?? [n.id]
  }
  function selectedNodes(ids: string[]) {
    if (!bundles.value.groups.size) return new Set(ids)
    const keys = new Set(ids)
    for (const group of bundles.value.groups.values())
      if (group.nodes.some((n) => keys.has(n.id))) for (const n of group.nodes) keys.add(n.id)
    return keys
  }
  const pin = shallowRef<Pin>(),
    pointer = shallowRef<Point>()
  // Ordinary wires must not invalidate the dense overview's shared sockets.
  const sharedOrigin = computed(() => (pin.value?.id === 'value' ? pin.value : undefined))
  const sharedInputs = computed(() => valueInputs(doc.value, specs.value, sharedOrigin.value))
  const popup = shallowRef<{ at: Point; client: Point; origin?: Pin }>()
  const box = shallowRef<{ x: number; y: number; w: number; h: number }>()
  // Release the compositor's scaled surface and redraw the dense overview at
  // the final resolution together, for wheel, touch and programmatic zoom.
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
  watch(compact, (small) => {
    if (
      small &&
      document.activeElement instanceof HTMLInputElement &&
      el.value?.contains(document.activeElement)
    )
      document.activeElement.blur()
  })
  const transform = computed(() => {
    const { x, y, zoom } = view.value
    return `translate3d(${x}px,${y}px,0) scale(${zoom})`
  })
  const onscreen = computed(() => {
    const { x, y, zoom: z } = view.value,
      { w, h } = size.value
    return items.value.filter(
      (n) =>
        n.x * z + x < w + 120 &&
        (n.x + width(n)) * z + x > -120 &&
        n.y * z + y < h + 120 &&
        (n.y + height(n)) * z + y > -120,
    )
  })
  const visible = computed(() =>
    bundles.value.groups.size
      ? onscreen.value.filter((n) => !bundles.value.members.has(n.id))
      : onscreen.value,
  )
  const visibleBundles = computed(() =>
    !bundles.value.groups.size
      ? []
      : onscreen.value.flatMap((proxy) => {
          const group = bundles.value.members.get(proxy.id)
          return group ? [{ group, proxy }] : []
        }),
  )
  const lookup = (id: string) => staging.value.get(id) ?? byId.value.get(id)
  function coord(p: Pin) {
    const n = lookup(p.node)
    return bundles.value.point(p) ?? (n ? pinAt(n, specs.value[n.kind], p) : null)
  }
  const fixedPaths = computed(() =>
    doc.value.edges.flatMap((e) => {
      const u = byId.value.get(e.source),
        v = byId.value.get(e.target)
      if (!u || !v) return []
      const projection = bundles.value
      const source = projection.members.get(e.source)
      if (source && source === projection.members.get(e.target)) return []
      const from: Pin = { node: e.source, id: e.out, side: 'out' }
      const to: Pin = { node: e.target, id: e.port, side: 'in' }
      const a = projection.point(from) ?? pinAt(u, specs.value[u.kind], from)
      const b = projection.point(to) ?? pinAt(v, specs.value[v.kind], to)
      return [
        {
          a,
          b,
          d: curve(a, b),
          stroke: color(e.out),
          key: edgeKey(e),
          source: e.source,
          target: e.target,
          u,
          v,
        },
      ]
    }),
  )
  function previewPin(p: Point, base: Block, next: Block) {
    if (bundles.value.members.has(base.id)) return { x: p.x + next.x - base.x, y: p.y + next.y - base.y }
    return {
      x: next.x + (p.x === base.x ? 0 : width(next)),
      y: next.y + (p.y - base.y) * (cardScale(next) / cardScale(base)),
    }
  }
  const paths = computed(() => {
    const moving = staging.value
    if (!moving.size) return fixedPaths.value
    return fixedPaths.value.map((e) => {
      const from = moving.get(e.source),
        to = moving.get(e.target)
      if (!from && !to) return e
      const a = from ? previewPin(e.a, e.u, from) : e.a
      const b = to ? previewPin(e.b, e.v, to) : e.b
      return { ...e, a, b, d: curve(a, b) }
    })
  })
  const wires = computed(() => {
    const { x, y, zoom: z } = view.value,
      { w, h } = size.value
    return paths.value.filter(
      ({ a, b }) =>
        (Math.min(a.x, b.x) - 208) * z + x < w &&
        (Math.max(a.x, b.x) + 208) * z + x > 0 &&
        Math.min(a.y, b.y) * z + y < h + 10 &&
        Math.max(a.y, b.y) * z + y > -10,
    )
  })
  const trace = computed(() => {
    if (!pin.value || !pointer.value) return ''
    const a = coord(pin.value)
    return a ? (pin.value.side === 'out' ? curve(a, pointer.value) : curve(pointer.value, a)) : ''
  })
  const world = (p: Point) => ({
    x: (p.x - view.value.x) / view.value.zoom,
    y: (p.y - view.value.y) / view.value.zoom,
  })
  function local(e: MouseEvent) {
    const r = el.value!.getBoundingClientRect()
    return { x: e.clientX - r.left, y: e.clientY - r.top }
  }
  function center() {
    return { x: size.value.w / 2, y: size.value.h / 2 }
  }
  function zoomAt(ratio: number, p = center()) {
    const w = world(p),
      zoom = clamp(view.value.zoom * ratio, 0.14, 2.25)
    view.value = { zoom, x: p.x - w.x * zoom, y: p.y - w.y * zoom }
  }
  function fitAll() {
    if (el.value) size.value = { w: el.value.clientWidth, h: el.value.clientHeight }
    view.value = fit(items.value, size.value.w, size.value.h)
  }
  function arrange() {
    edit({ nodes: layout(doc.value) })
    fitAll()
  }
  function wheel(e: WheelEvent) {
    const target = e.target as Element
    // Native picker options and their padding bubble wheel events through the stage.
    if (target.closest('.port-menu, :is(select:open)')) return
    if (target.matches('input:focus,select:focus') && !e.ctrlKey) {
      e.preventDefault()
      return
    }
    e.preventDefault()
    if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      view.value = {
        ...view.value,
        x: view.value.x - (e.deltaX || e.deltaY),
        y: view.value.y - (e.deltaX ? e.deltaY : 0),
      }
    } else
      zoomAt(Math.exp(-Math.max(-110, Math.min(110, e.deltaY)) * (e.ctrlKey ? 0.009 : 0.002)), local(e))
  }
  const pinOf = (el: Element | null, e: PointerEvent): Pin | undefined => {
    const data = el?.closest<HTMLElement>('[data-pin]')?.dataset
    if (data) return { node: data.owner!, side: data.side as Pin['side'], id: data.pin! }
    if (view.value.zoom >= 0.29 || doc.value.nodes.length < 160) return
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
    start: Point
    offset: Point
    keys: Set<string>
    moved: boolean
    duplicate: boolean
  }
  let drag: Gesture | undefined
  const touches = new Map<number, Point>()
  let distance = 0
  // A keyboard edit can replace the source nodes before pointerup. Never
  // commit a preview against another document or copy a different selection.
  watch(
    [doc, selected, readonly],
    () => {
      if (drag?.type === 'nodes') cancel()
    },
    { flush: 'sync' },
  )
  function start(e: PointerEvent) {
    if (
      (e.target as Element).closest(
        'input,select,textarea,button:not([data-pin]):not([data-cluster]),.hud,.port-menu,.inline,.nodrag',
      ) ||
      e.button > 1
    )
      return
    // pointerdown precedes the previous field's native blur. Commit its edit
    // before starting a gesture so it is included in the move or duplicate.
    finishDraftInput()
    popup.value = undefined
    const p = local(e)
    touches.set(e.pointerId, p)
    // Capturing a click on the stage suppresses native dblclick on a card.
    // Wait for real movement before transferring a node gesture to the stage.
    if (
      touches.size > 1 ||
      !(e.target as Element).closest('[data-node]') ||
      (e.target as Element).closest('[data-pin]')
    )
      el.value!.setPointerCapture(e.pointerId)
    if (touches.size > 1) {
      drag = undefined
      staging.value = new Map()
      box.value = undefined
      pin.value = undefined
      distance = 0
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
    drag = {
      type,
      start: p,
      offset: view.value,
      keys: selectedNodes(selected.value),
      moved: false,
      duplicate: type === 'nodes' && e.altKey,
    }
  }
  function move(e: PointerEvent) {
    const p = local(e)
    if (touches.has(e.pointerId)) touches.set(e.pointerId, p)
    if (touches.size === 2) {
      const [a, b] = [...touches.values()]
      const d = Math.hypot(a.x - b.x, a.y - b.y)
      if (distance && d) zoomAt(d / distance, { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 })
      distance = d
      return
    }
    if (pin.value) pointer.value = world(p)
    if (!drag) return
    const dx = p.x - drag.start.x,
      dy = p.y - drag.start.y
    if (!drag.moved && Math.hypot(dx, dy) < 4) return
    if (!drag.moved && touches.has(e.pointerId) && e.buttons && !el.value!.hasPointerCapture(e.pointerId))
      el.value!.setPointerCapture(e.pointerId)
    drag.moved = true
    if (drag.type === 'pan') view.value = { ...view.value, x: dx + drag.offset.x, y: dy + drag.offset.y }
    if (drag.type === 'nodes') {
      const next = new Map<string, Block>()
      for (const key of drag.keys) {
        const n = byId.value.get(key)
        if (n)
          next.set(key, {
            ...n,
            x: Math.round(n.x + dx / view.value.zoom),
            y: Math.round(n.y + dy / view.value.zoom),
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
    touches.delete(e.pointerId)
    if (!drag) return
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
    drag = undefined
    staging.value = new Map()
    popup.value = undefined
    pin.value = undefined
    pointer.value = undefined
    box.value = undefined
    touches.clear()
  }
  function menu(p = center(), origin?: Pin) {
    if (readonly.value) return
    popup.value = {
      at: world(p),
      client: {
        x: clamp(p.x, 4, Math.max(4, size.value.w - addMenuSize.width - 4)),
        y: clamp(p.y, 4, Math.max(4, size.value.h - addMenuSize.height - 4)),
      },
      origin,
    }
  }
  // Pan only when necessary. Keep a paired prompt in view if both cards fit.
  function revealAdded(cards: Block[]) {
    const v = view.value
    const { w, h } = size.value
    const controls = el.value?.parentElement?.querySelectorAll<HTMLElement>('.hud') ?? []
    const frame = (box: ReturnType<typeof bounds>) => {
      const width = box.w * v.zoom,
        height = box.h * v.zoom
      const start = v.x + box.x * v.zoom
      const left = clamp(start, 12, Math.max(12, w - width - 12))
      let top = 12,
        bottom = h - 12
      for (const hud of controls) {
        if (
          !hud.offsetWidth ||
          hud.offsetLeft >= left + width + 8 ||
          hud.offsetLeft + hud.offsetWidth <= left - 8
        )
          continue
        if (hud.offsetTop < h / 2) top = Math.max(top, hud.offsetTop + hud.offsetHeight + 8)
        else bottom = Math.min(bottom, hud.offsetTop - 8)
      }
      const y = v.y + box.y * v.zoom
      return {
        fits: width <= w - 24 && height <= bottom - top,
        dx: left - start,
        dy: clamp(y, top, Math.max(top, bottom - height)) - y,
      }
    }
    const group = frame(bounds(cards))
    const { dx, dy } = cards.length === 1 || group.fits ? group : frame(bounds([cards[0]]))
    if (dx || dy) view.value = { ...v, x: v.x + dx, y: v.y + dy }
  }
  function place(kind: string, p?: Point) {
    const at = popup.value?.at ?? world(p ?? center())
    if (!specs.value[kind]) {
      notify('找不到该节点')
      return
    }
    const previous = doc.value.nodes.length
    const created = add(
      kind,
      { x: at.x - (popup.value?.origin?.side === 'out' ? 0 : 115), y: at.y - 64 },
      popup.value?.origin,
      items.value,
    )
    popup.value = undefined
    if (created) revealAdded(doc.value.nodes.slice(previous))
  }
  function resize() {
    if (!el.value) return
    const prev = size.value
    const w = el.value.clientWidth,
      h = el.value.clientHeight
    size.value = { w, h }
    const prior = viewport.value
    viewport.value = size.value
    if (!prev.w && resume) view.value = resizedView(items.value, view.value, prior, size.value)
    else if (!prev.w) {
      if (!doc.value.view) fitAll()
      else view.value = restoredView(doc.value, viewport.value)
    } else view.value = resizedView(items.value, view.value, prev, size.value)
  }
  const observer = new ResizeObserver(resize)
  function releaseOutside(e: PointerEvent) {
    if (touches.has(e.pointerId) && !el.value?.contains(e.target as Node)) cancel()
  }
  onMounted(() => {
    resize()
    observer.observe(el.value!)
    window.addEventListener('pointerup', releaseOutside)
  })
  onUnmounted(() => {
    window.clearTimeout(settle)
    observer.disconnect()
    window.removeEventListener('pointerup', releaseOutside)
  })
  watch(focus, ({ fit, id }) => {
    if (fit) fitAll()
    else if (id) {
      const n = bundles.value.members.get(id)?.proxy ?? byId.value.get(id)
      if (!n) return
      const v = view.value
      const left = n.x * v.zoom + v.x,
        top = n.y * v.zoom + v.y
      // Opening a visible field shouldn't push its neighbouring nodes off screen.
      if (
        v.zoom >= 0.6 &&
        left >= 12 &&
        top >= 12 &&
        left + width(n) * v.zoom <= size.value.w - 12 &&
        top + height(n) * v.zoom <= size.value.h - 12
      )
        return
      const zoom = Math.max(0.8, view.value.zoom),
        p = center()
      view.value = { x: p.x - (n.x + width(n) / 2) * zoom, y: p.y - (n.y + height(n) / 2) * zoom, zoom }
    }
  })
  return {
    previewSize,
    previewRows,
    resizeRows,
    toggleDetails,
    items,
    moving,
    tool,
    transform,
    zooming,
    visible,
    visibleBundles,
    compact,
    wires,
    trace,
    pin,
    sharedInputs,
    popup,
    box,
    fitAll,
    zoomAt,
    wheel,
    place,
    menu,
    start,
    move,
    end,
    cancel,
    arrange,
    local,
    size,
  }
}
