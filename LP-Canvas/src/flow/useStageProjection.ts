import { computed, type Ref } from 'vue'
import { color, curve, width, height, pinAt } from './visual.ts'
import { edgeKey } from './graph.ts'
import { valueInputs } from './valuePorts.ts'
import { projectBundles, projectedItems } from './subflows.ts'
import { cardScale } from './dimensions.ts'
import type { Block, Pin, Point, Spec, View, Workflow } from './types.ts'

type Source<T> = Readonly<Ref<T>>

// A pan can change the transform without crossing a single card or wire.
// Keep the previous list in that case. Allocate only when the ordered objects
// differ, including a dragged card whose ID and position in the list are fixed.
function visibleSubset<T>(rows: T[], previous: T[] | undefined, include: (row: T) => boolean): T[] {
  const base = previous ?? rows
  let result: T[] | undefined
  let count = 0
  for (const row of rows) {
    if (!include(row)) continue
    if (!result && base[count] !== row) result = base.slice(0, count)
    result?.push(row)
    count++
  }
  return result ?? (count === base.length ? base : base.slice(0, count))
}

interface Scene {
  doc: Source<Workflow>
  specs: Source<Record<string, Spec>>
  readonly: Source<boolean>
  view: Source<View>
  size: Source<{ w: number; h: number }>
  displayed: Source<Block[]>
  byId: Source<Map<string, Block>>
  staging: Source<Map<string, Block>>
  pin: Source<Pin | undefined>
  pointer: Source<Point | undefined>
}

// Project a draft into visible cards and wires. Gesture handling owns all writes.
// In particular, panning and dragging must not rebuild the stationary Béziers.
export function useStageProjection({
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
}: Scene) {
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
  // Ordinary wires must not invalidate the dense overview's shared sockets.
  const sharedOrigin = computed(() => (pin.value?.id === 'value' ? pin.value : undefined))
  const sharedInputs = computed(() => valueInputs(doc.value, specs.value, sharedOrigin.value))
  const transform = computed(() => {
    const { x, y, zoom } = view.value
    return `translate3d(${x}px,${y}px,0) scale(${zoom})`
  })
  // The raster is overscanned independently. Exclude collapsed members here
  // just as for DOM cards, but don't rebuild it on every pointer move.
  const rasterItems = computed(() => {
    const { members } = bundles.value
    return members.size ? displayed.value.filter((n) => !members.has(n.id)) : displayed.value
  })
  const onscreen = computed<Block[]>((last) => {
    const { x, y, zoom: z } = view.value,
      { w, h } = size.value
    // At overview scales 120 screen pixels can span several extra rows
    // of controls. Limit overscan in graph space with a small screen floor.
    const margin = Math.min(120, Math.max(48, 120 * z))
    return visibleSubset(
      items.value,
      last,
      (n) =>
        n.x * z + x < w + margin &&
        (n.x + width(n)) * z + x > -margin &&
        n.y * z + y < h + margin &&
        (n.y + height(n)) * z + y > -margin,
    )
  })
  const visible = computed<Block[]>((last) => {
    const { members } = bundles.value
    return members.size ? visibleSubset(onscreen.value, last, (n) => !members.has(n.id)) : onscreen.value
  })
  // Keep one decision for painting and hit-testing. A small overlap avoids
  // mounting a hundred DOM cards repeatedly at a zoom or visibility boundary.
  const dense = computed<boolean>(
    (previous) =>
      doc.value.nodes.length >= 160 &&
      view.value.zoom < (previous ? 0.3 : 0.29) &&
      visible.value.length >= (previous ? 80 : 90),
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
  const wires = computed<typeof paths.value>((last) => {
    const { x, y, zoom: z } = view.value,
      { w, h } = size.value
    return visibleSubset(
      paths.value,
      last,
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
  return {
    moving,
    bundles,
    items,
    members,
    selectedNodes,
    sharedInputs,
    transform,
    visible,
    dense,
    rasterItems,
    visibleBundles,
    wires,
    trace,
  }
}
