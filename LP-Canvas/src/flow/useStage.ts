import { tx } from '../i18n/core.ts'
import { useTemplateRef, computed, nextTick, onBeforeUnmount, shallowRef, watch } from 'vue'
import { locateRow } from './fieldIssues'
import { notify, specs } from '../client'
import { doc, edit, focus, readonly, selected, view, add } from './editor'
import { bounds, clamp, width, height, layout } from './visual'
import { useCardDetails } from './useCardDetails'
import { useStageProjection } from './useStageProjection'
import { useStageGestures } from './useStageGestures'
import { useStageViewport } from './useStageViewport'
import type { Block, Pin, Point } from './types'

export interface AddMenu {
  at: Point
  client: Point
  origin?: Pin
}
export function useStage(resume = false) {
  const el = useTemplateRef<HTMLElement>('stage')
  const size = shallowRef({ w: 0, h: 0 })
  // Hysteresis prevents jitter from a precision trackpad at the boundary.
  const compact = computed<boolean>(
    (previous) => view.value.zoom < (previous === undefined ? 0.46 : previous ? 0.48 : 0.44),
  )
  const { displayed, byId, showField, toggleFold, toggleDetails, previewRows, resizeRows } = useCardDetails(
    compact,
    size,
  )
  const staging = shallowRef<Map<string, Block>>(new Map())
  function previewSize(id: string, size?: Pick<Block, 'card_width' | 'card_scale'>) {
    const node = byId.value.get(id)
    if (!node || !size || readonly.value) {
      if (staging.value.has(id)) staging.value = new Map()
      return
    }
    if (gestures.busy()) gestures.cancel()
    staging.value = new Map([[id, { ...node, ...size }]])
  }
  const pin = shallowRef<Pin>(),
    pointer = shallowRef<Point>()
  const scene = useStageProjection({
    doc,
    view,
    specs,
    readonly,
    size,
    displayed,
    byId,
    staging,
    pin,
    pointer,
  })
  const { items, bundles } = scene
  const navigation = useStageViewport(el, size, items, resume)
  const { center, local, world, resize, fitAll, zoomAt, actualSize, wheel, zooming, interrupt } = navigation
  const popup = shallowRef<AddMenu>()
  const gestures = useStageGestures({
    el,
    scene,
    navigation,
    byId,
    staging,
    pin,
    pointer,
    menu,
    dismissPopup: () => {
      popup.value = undefined
    },
  })
  // The library's many static SVGs otherwise enter Chromium's paint-layer
  // calculation on each frame. The hint must expire even for a pending wire.
  const interacting = shallowRef(false)
  let release = 0
  watch([view, staging, pointer, gestures.box], () => {
    interacting.value = true
    window.clearTimeout(release)
    release = window.setTimeout(() => (interacting.value = false), 140)
  })
  onBeforeUnmount(() => window.clearTimeout(release))
  function cancel() {
    interrupt()
    gestures.cancel()
  }
  watch(compact, (small) => {
    if (
      small &&
      document.activeElement instanceof HTMLInputElement &&
      el.value?.contains(document.activeElement)
    )
      document.activeElement.blur()
  })
  function arrange() {
    edit({ nodes: layout(doc.value) })
    fitAll()
  }
  function menu(p = center(), origin?: Pin) {
    if (readonly.value) return
    interrupt()
    popup.value = { at: world(p), client: p, origin }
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
    interrupt()
    const at = popup.value?.at ?? world(p ?? center())
    if (!specs.value[kind]) {
      notify(tx('找不到该节点'))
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
  watch(focus, async (request) => {
    interrupt()
    const { fit, id, field } = request
    if (fit) fitAll()
    else if (id) {
      if (field) {
        showField(id, field)
        // Reopening the inspector can change the viewport and the mounted cards.
        await nextTick()
        if (!el.value || focus.value !== request || !selected.value.includes(id)) return
        if (el.value.clientWidth !== size.value.w || el.value.clientHeight !== size.value.h) resize()
        if (compact.value) view.value = { ...view.value, zoom: 0.8 }
      }
      const n = bundles.value.members.get(id)?.proxy ?? byId.value.get(id)
      if (!n) return
      const v = view.value
      const left = n.x * v.zoom + v.x,
        top = n.y * v.zoom + v.y
      // Opening a visible field shouldn't push its neighbouring nodes off screen.
      const inView =
        v.zoom >= 0.6 &&
        left >= 12 &&
        top >= 12 &&
        left + width(n) * v.zoom <= size.value.w - 12 &&
        top + height(n) * v.zoom <= size.value.h - 12
      if (!inView) {
        const zoom = Math.max(0.8, v.zoom),
          p = center()
        view.value = { x: p.x - (n.x + width(n) / 2) * zoom, y: p.y - (n.y + height(n) / 2) * zoom, zoom }
      }
      if (!field) return
      await nextTick()
      if (!el.value || focus.value !== request || !selected.value.includes(id)) return
      const row = el.value.querySelector<HTMLElement>(
        `[data-node="${CSS.escape(id)}"] [data-param="${CSS.escape(field)}"]`,
      )
      if (!row) return
      const list = row.closest<HTMLElement>('.inline-extras')
      // The list uses unscaled layout pixels. scrollIntoView would also scroll
      // the transformed stage and break its pointer coordinates.
      if (list) list.scrollTop = row.offsetTop - (list.clientHeight - row.offsetHeight) / 2
      locateRow(row)
      const rect = row.getBoundingClientRect(),
        area = el.value.getBoundingClientRect()
      if (rect.top < area.top + 12 || rect.bottom > area.bottom - 64) {
        const dy = area.top + (area.height - 52) / 2 - (rect.top + rect.bottom) / 2
        view.value = { ...view.value, y: view.value.y + dy }
      }
    }
  })
  return {
    previewSize,
    previewRows,
    resizeRows,
    toggleFold,
    toggleDetails,
    items,
    moving: scene.moving,
    tool: gestures.tool,
    transform: scene.transform,
    interacting,
    zooming,
    visible: scene.visible,
    dense: scene.dense,
    rasterItems: scene.rasterItems,
    visibleBundles: scene.visibleBundles,
    compact,
    wires: scene.wires,
    trace: scene.trace,
    pin,
    sharedInputs: scene.sharedInputs,
    popup,
    box: gestures.box,
    fitAll,
    zoomAt,
    actualSize,
    wheel,
    place,
    menu,
    start: gestures.start,
    move: gestures.move,
    end: gestures.end,
    lost: gestures.lost,
    cancel,
    arrange,
    local,
    size,
  }
}
