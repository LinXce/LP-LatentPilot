import { tx } from '../i18n/core.ts'
import { detailHeight, height, width, type StageBlock } from './dimensions.ts'
import { startField } from './startMode.ts'
import type { Block, Pin, Point, Spec, Workflow, Socket } from './types.ts'

// The compiler and file format keep the real nodes and links. This projection
// is for hit testing, wires and the minimap only. It never enters undo history.
export const bundleWidth = 304
export const bundleHeader = 48
export const socketPitch = 24
export const bundleRow = 38
export const bundleLimit = 5
export interface BundlePin extends Pin {
  socket: Socket
  label: string
  y: number
  connected: boolean
}
export interface Bundle {
  group: string
  name: string
  nodes: Block[]
  inputs: BundlePin[]
  outputs: BundlePin[]
  proxy: StageBlock
  bodyTop: number
  fieldCount: number
  rowCount: number
}
type Specs = Record<string, Spec>
const portId = (id: string, side: string, port: string) => id + ':' + side + ':' + port
export function projectBundles(w: Workflow, specs: Specs, expandAll = false) {
  const groups = new Map<string, Bundle>()
  const members = new Map<string, Bundle>()
  const coords = new Map<string, Point>()
  const point = (p: Pin) => coords.get(portId(p.node, p.side, p.id))
  const view = { groups, members, point }
  if (expandAll || !w.nodes.some((n) => n.bundle?.compact)) return view
  const clustered = new Map<string, Block[]>()
  for (const n of w.nodes)
    if (n.group) {
      if (!clustered.has(n.group)) clustered.set(n.group, [])
      clustered.get(n.group)!.push(n)
    }
  const index = new Map(w.nodes.map((n) => [n.id, n]))
  const connected = new Set<string>(),
    external = new Set<string>()
  for (const e of w.edges) {
    const a = portId(e.source, 'out', e.out),
      b = portId(e.target, 'in', e.port)
    connected.add(a)
    connected.add(b)
    if (index.get(e.source)?.group !== index.get(e.target)?.group) {
      external.add(a)
      external.add(b)
    }
  }
  for (const [group, nodes] of clustered) {
    const title = nodes[0].bundle?.name
    if (
      nodes.length < 2 ||
      !title ||
      nodes.some(
        (n) => !n.bundle?.compact || n.bundle.name !== title || specs[n.kind]?.version !== n.version,
      )
    )
      continue
    const x = Math.min(...nodes.map((n) => n.x)),
      y = Math.min(...nodes.map((n) => n.y))
    const pins = (side: Pin['side']) => {
      const result: BundlePin[] = []
      for (const node of nodes)
        for (const socket of specs[node.kind][side === 'in' ? 'inputs' : 'outputs']) {
          const key = portId(node.id, side, socket.id)
          if (
            !external.has(key) &&
            (connected.has(key) || socket.id === 'value' || (socket.module && !socket.required))
          )
            continue
          const dy = bundleHeader + socketPitch * (result.length + 0.5)
          result.push({
            side,
            node: node.id,
            id: socket.id,
            label: socket.label,
            socket,
            connected: connected.has(key),
            y: dy,
          })
        }
      const total = new Map<string, number>(),
        seen = new Map<string, number>()
      for (const p of result) total.set(p.label, (total.get(p.label) ?? 0) + 1)
      for (const p of result)
        if (total.get(p.label)! > 1) {
          const n = (seen.get(p.label) ?? 0) + 1
          seen.set(p.label, n)
          p.label += ' · ' + (index.get(p.node)?.label || n)
        }
      return result
    }
    const inputs = pins('in'),
      outputs = pins('out')
    const bodyTop = bundleHeader + socketPitch * Math.max(inputs.length, outputs.length) + 6
    const fieldCount = nodes.reduce((total, n) => total + n.bundle!.fields.length, 0)
    // Each resume field has a selector and a file control on separate lines.
    const rowCount = fieldCount + nodes.filter((n) => n.bundle!.fields.some(startField)).length
    const proxy: StageBlock = {
      id: nodes[0].id,
      kind: 'bundle',
      version: 1,
      params: {},
      x,
      y,
      card_width: bundleWidth,
      [detailHeight]: bodyTop + Math.min(bundleLimit, rowCount) * bundleRow + 36,
    }
    const bundle = { group, name: title, nodes, inputs, outputs, proxy, bodyTop, fieldCount, rowCount }
    groups.set(group, bundle)
    for (const node of nodes) members.set(node.id, bundle)
  }
  // Keep the compact view out of adjacent rows without relocating originals.
  const occupied = w.nodes.filter((n) => !members.has(n.id))
  for (const group of groups.values()) {
    const card = group.proxy
    const blocked = occupied
      .filter((n) => n.x + width(n) + 12 > card.x && n.x < card.x + bundleWidth + 12)
      .map((n) => [n.y - height(card) - 18, n.y + height(n) + 18])
      .sort((a, b) => a[0] - b[0])
    let top = card.y,
      bottom = card.y
    for (const [lo, hi] of blocked) if (lo < bottom && hi > bottom) bottom = hi
    for (const [lo, hi] of blocked.reverse()) if (lo < top && hi > top) top = lo
    card.y = card.y - top <= bottom - card.y ? top : bottom
    occupied.push(card)
    for (const pin of [...group.inputs, ...group.outputs])
      coords.set(portId(pin.node, pin.side, pin.id), {
        x: card.x + (pin.side === 'out' ? bundleWidth : 0),
        y: card.y + pin.y,
      })
  }
  return view
}

export function projectedItems(
  blocks: Block[],
  view: ReturnType<typeof projectBundles>,
  moving: Map<string, Block>,
) {
  if (!view.groups.size && !moving.size) return blocks
  const result: Block[] = []
  for (const n of blocks) {
    const group = view.members.get(n.id)
    if (!group) {
      result.push(moving.get(n.id) ?? n)
      continue
    }
    if (group.proxy.id !== n.id) continue
    const next = moving.get(n.id)
    result.push(
      next
        ? { ...group.proxy, x: group.proxy.x + next.x - n.x, y: group.proxy.y + next.y - n.y }
        : group.proxy,
    )
  }
  return result
}

export function wrapNodes(
  nodes: Block[],
  ids: Set<string>,
  group: string,
  name: string,
  fields: Record<string, string[]>,
  compact = true,
) {
  if (ids.size < 2 || !name.trim() || name.trim().length > 120)
    throw Error(tx('请先选择多个节点并填写子工作流名称'))
  return nodes.map((n) =>
    ids.has(n.id)
      ? { ...n, group, bundle: { name: name.trim(), fields: [...(fields[n.id] ?? [])], compact } }
      : n,
  )
}
export function toggleBundle(nodes: Block[], group: string, compact: boolean) {
  return nodes.map((n) => (n.group === group && n.bundle ? { ...n, bundle: { ...n.bundle, compact } } : n))
}
