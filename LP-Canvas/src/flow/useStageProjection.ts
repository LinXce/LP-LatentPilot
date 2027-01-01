import { computed, type Ref } from 'vue'
import { color, curve, width, height, pinAt } from './visual.ts'
import { edgeKey } from './graph.ts'
import { valueInputs } from './valuePorts.ts'
import { projectBundles, projectedItems } from './subflows.ts'
import { cardScale } from './dimensions.ts'
import type { Block, Pin, Point, Spec, View, Workflow } from './types.ts'

type Source<T> = Readonly<Ref<T>>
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
  return {
    moving,
    bundles,
    items,
    members,
    selectedNodes,
    sharedInputs,
    transform,
    visible,
    visibleBundles,
    wires,
    trace,
  }
}
