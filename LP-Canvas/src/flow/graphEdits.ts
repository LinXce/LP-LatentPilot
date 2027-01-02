import { tx } from '../i18n/core.ts'
import { remapSubsetKeys } from './branches.ts'
import { placeCard } from './dimensions.ts'
import { connect, edgeKey, id, newBlock, node } from './graph.ts'
import { makePart, parts, partSeed } from './modules.ts'
import type { Block, Capabilities, Pin, Point, Workflow } from './types.ts'
import { exceedsCapacity } from './workflowSize.ts'

export type Fragment = Pick<Workflow, 'nodes' | 'edges'>

// Assemble the entire drop before committing an edit. Rejecting a connection
// must not leave the new card (or an automatically added prompt list) behind.
export function planAddition(
  w: Workflow,
  kind: string,
  at: Point,
  capabilities: Pick<Capabilities, 'nodes' | 'features'>,
  origin?: Pin,
  visible: readonly Block[] = w.nodes,
) {
  const specs = capabilities.nodes
  const spec = specs[kind]
  if (!spec) return
  const host = origin?.side === 'in' && spec.module && origin.id === kind ? node(w, origin.node) : undefined
  const slot = host && parts(w, host, specs).find((p) => p.kind === kind)
  if (slot?.invalid) return { error: tx('请先检查该组件的现有连线') }
  const x = Math.round(at.x),
    y = Math.round(at.y)
  const block =
    host && slot
      ? makePart(slot.source ?? partSeed(w, host, kind), kind, slot.fields, x, y)
      : newBlock(kind, x, y, kind === 'value' ? { 'training.batch_size': 1 } : {})
  if (!slot && (kind === 'subset' || kind === 'caption') && capabilities.features.includes('auto_captions'))
    block.params['data.caption_format'] = 'auto'
  const occupied = visible === w.nodes ? visible : [...w.nodes, ...visible]
  Object.assign(block, placeCard(occupied, block))
  const flow = { ...w, nodes: [...w.nodes, block] }
  if (kind === 'checkpoint')
    block.params = { 'training.checkpoint_every': 0, 'training.checkpoint_every_epochs': 1 }
  if (origin) {
    const side = origin.side === 'in' ? 'out' : 'in'
    for (const socket of side === 'out' ? spec.outputs : spec.inputs) {
      try {
        flow.edges = connect(flow, origin, { node: block.id, id: socket.id, side }, specs)
        break
      } catch {
        continue
      }
    }
    if (flow.edges === w.edges) return { error: tx('未找到对应端口') }
  }
  if (
    kind === 'sample' &&
    specs.prompts &&
    capabilities.features.includes('training_sinks') &&
    !flow.edges.some((edge) => edge.target === block.id && edge.port === 'prompts')
  ) {
    const prompts = newBlock('prompts', block.x - 318, block.y + 40)
    Object.assign(prompts, placeCard([...occupied, block], prompts))
    flow.nodes.push(prompts)
    flow.edges = [...flow.edges, { source: prompts.id, target: block.id, out: 'prompts', port: 'prompts' }]
  }
  return { flow, block, copied: !!slot?.source }
}

export function removal(w: Workflow, selected: string[], edge: string) {
  if (edge) {
    const edges = w.edges.filter((e) => edgeKey(e) !== edge)
    // A wire may already have disappeared on undo. A no-op would discard redo.
    return edges.length === w.edges.length ? undefined : { edges }
  }
  if (!selected.length) return
  const ids = new Set(selected)
  return {
    nodes: w.nodes.filter((n) => !ids.has(n.id)),
    edges: w.edges.filter((e) => !ids.has(e.target) && !ids.has(e.source)),
  }
}

export function selectedFragment(w: Workflow, selected: string[]): Fragment {
  const ids = new Set(selected)
  return {
    nodes: w.nodes.filter((n) => ids.has(n.id)),
    edges: w.edges.filter((e) => ids.has(e.source) && ids.has(e.target)),
  }
}

export function duplicateFragment(w: Workflow, clip: Fragment, offset: Point) {
  const keys = new Map(clip.nodes.map((n) => [n.id, id()]))
  if (exceedsCapacity(w.nodes.length + keys.size, w.edges.length + clip.edges.length)) return
  const groups = new Map<string, string>()
  const extra = clip.nodes.map((n) => {
    const next = { ...n, id: keys.get(n.id)!, x: n.x + offset.x, y: n.y + offset.y }
    if (n.group) {
      if (!groups.has(n.group)) groups.set(n.group, id())
      next.group = groups.get(n.group)
    }
    return remapSubsetKeys(next, keys)
  })
  const links = clip.edges.map((e) => ({ ...e, source: keys.get(e.source)!, target: keys.get(e.target)! }))
  return { nodes: [...w.nodes, ...extra], edges: [...w.edges, ...links], selected: extra.map((n) => n.id) }
}
