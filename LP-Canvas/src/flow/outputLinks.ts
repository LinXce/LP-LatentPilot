import type { Block, Capabilities, Link, Workflow } from './types.ts'
import { freeColumnY, height, width } from './dimensions.ts'

export const isSaveLink = (e: Link) => e.out === 'output' && e.port === 'output'
export const sinks = ['output', 'checkpoint', 'sample']
export const isSinkLink = (e: Link) => sinks.includes(e.out) && e.port === e.out
const reverse = (e: Link): Link => ({ ...e, source: e.target, target: e.source })

// The canvas draws train → save. Execution still resolves the save node and
// its own inputs before training. An observer is never a training dependency.
export function orientSaveLinks(
  w: Pick<Workflow, 'nodes' | 'edges'>,
  direction: 'canvas' | 'execution',
  byId?: ReadonlyMap<string, Block>,
) {
  if (!w.edges.some(isSinkLink)) return w.edges
  const downstream = direction === 'canvas'
  const nodes = byId ?? new Map(w.nodes.map((n) => [n.id, n]))
  return w.edges.map((edge) => {
    if (!isSinkLink(edge)) return edge
    const task = nodes.get(downstream ? edge.target : edge.source)
    const policy = nodes.get(downstream ? edge.source : edge.target)
    if (task?.kind !== 'train' || policy?.kind !== edge.out || task.version !== 1 || policy.version !== 1)
      return edge
    return reverse(edge)
  })
}

// Called on a freshly parsed copy, never on a saved record or a live page.
// Move only legacy policies that are still on the input side. Keep authored
// groups together and leave unrelated nodes, parameters and shared ids alone.
export function migrateSaveLinks(w: Workflow) {
  const nodes = new Map(w.nodes.map((n) => [n.id, n]))
  const edges = orientSaveLinks(w, 'canvas', nodes)
  const moved = new Map<string, Block>()
  for (const [i, edge] of edges.entries()) {
    if (edge === w.edges[i]) continue
    const task = nodes.get(edge.source)!
    if (task.x > (moved.get(edge.target)?.x ?? -Infinity)) moved.set(edge.target, task)
  }
  if (!moved.size) return
  w.edges = edges
  for (const [key, task] of moved) {
    const policy = nodes.get(key)!
    if (policy.group || policy.x >= task.x + width(task)) continue
    const x = task.x + width(task) + 90
    const y = freeColumnY(
      w.nodes.filter((n) => n !== policy),
      { ...policy, x, y: task.y },
    )
    if (Math.max(Math.abs(x), Math.abs(y)) >= 1e7) continue
    Object.assign(policy, { x, y })
    // Fit once if the new output would otherwise be outside the restored view.
    if (
      w.view &&
      (!w.viewport ||
        x * w.view.zoom + w.view.x < 0 ||
        y * w.view.zoom + w.view.y < 0 ||
        (x + width(policy)) * w.view.zoom + w.view.x > w.viewport.w ||
        (y + height(policy)) * w.view.zoom + w.view.y > w.viewport.h)
    ) {
      delete w.view
      delete w.viewport
    }
  }
}

// An older v1 service expects the inverse edge. Adapt just the two pins for
// editing and restore the previous direction at the request boundary.
export function alignSavePins(live: Capabilities, bundled: Capabilities) {
  const { train, output, sample } = live.nodes
  if (
    !live.features.includes('training_sinks') &&
    train?.version === 1 &&
    sample?.version === 1 &&
    train.inputs.some((s) => s.id === 'sample') &&
    sample.outputs.some((s) => s.id === 'sample')
  ) {
    train.inputs = train.inputs.filter((s) => s.id !== 'sample')
    train.outputs.push(bundled.nodes.train.outputs.find((s) => s.id === 'sample')!)
    sample.outputs = sample.outputs.filter((s) => s.id !== 'sample')
    sample.inputs.unshift(bundled.nodes.sample.inputs.find((s) => s.id === 'sample')!)
  }
  // Some services already use the right-hand socket but still publish its previous caption.
  const save = train?.outputs.find((s) => s.id === 'output')
  if (save && train.version === 1 && output?.version === 1) save.label = '保存'
  if (
    live.features.includes('output_sink') ||
    train?.version !== 1 ||
    output?.version !== 1 ||
    !train.inputs.some((s) => s.id === 'output') ||
    !output.outputs.some((s) => s.id === 'output')
  )
    return
  train.inputs = train.inputs.filter((s) => s.id !== 'output')
  train.outputs.unshift(bundled.nodes.train.outputs.find((s) => s.id === 'output')!)
  output.outputs = output.outputs.filter((s) => s.id !== 'output')
  output.inputs.unshift(bundled.nodes.output.inputs.find((s) => s.id === 'output')!)
}
export function engineFlow(w: Workflow, cap: Capabilities): Workflow {
  if (cap.features.includes('training_sinks') && cap.features.includes('output_sink')) return w
  const edges = orientSaveLinks(w, 'execution').map((edge, i) =>
    cap.features.includes(edge.out === 'output' ? 'output_sink' : 'training_sinks') ? w.edges[i] : edge,
  )
  return { ...w, edges }
}
