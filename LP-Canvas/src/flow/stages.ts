import { before, link, modelChain, newBlock } from './graph.ts'
import { width, freeColumnY } from './dimensions.ts'
import { durationKey, steps, epochs } from './duration.ts'
import { dataStages, scheduleFor, endEpoch } from './dataStages.ts'
import { effective } from './modules.ts'
import type { Block, Workflow } from './types.ts'

export const maxStages = 32

// Add a stage to one task, even when a sibling shares its entire upstream chain.
export function appendStage(w: Workflow, task: Block) {
  const { adapter, stages } = modelChain(w, task.id)
  if (task.kind !== 'train' || !adapter || stages.length >= maxStages) return
  const previous = stages.at(-1)
  const source = previous ?? adapter
  const p = effective(w, previous ?? task)
  const lastData = !previous ? dataStages(w, scheduleFor(w, task)).at(-1) : undefined
  const duration = lastData ? (lastData.unit === endEpoch ? epochs : steps) : durationKey(p)
  const value = lastData?.end ?? p[duration]
  const stage = newBlock(
    'train_stage',
    source.x + width(source) + 48,
    source.y,
    typeof value === 'number' && value > 0 ? { [duration]: value } : {},
  )
  // Open a column only if there is no room before this task.
  const shift = Math.max(0, stage.x + width(stage) + 48 - task.x)
  const nodes = shift
    ? w.nodes.map((n) => (n.x >= task.x && n.id !== source.id ? { ...n, x: n.x + shift } : n))
    : [...w.nodes]
  stage.y = freeColumnY(nodes, stage)
  nodes.push(stage)
  const edges = w.edges.map((e) =>
    e.target === task.id && e.port === 'adapted' ? { ...e, target: stage.id } : e,
  )
  edges.push(link(stage.id, task.id, 'adapted'))
  return { stage, change: { nodes, edges } }
}

export function detachStage(w: Workflow, task: Block) {
  const last = before(w, task.id, 'adapted')
  if (task.kind !== 'train' || last?.kind !== 'train_stage') return
  const previous = before(w, last.id, 'adapted')
  if (!previous) return
  const shared = w.edges.some((e) => e.source === last.id && e.target !== task.id)
  return {
    nodes: shared ? w.nodes : w.nodes.filter((n) => n.id !== last.id),
    edges: w.edges
      .filter((e) => shared || e.target !== last.id)
      .map((e) => (e.target === task.id && e.port === 'adapted' ? { ...e, source: previous.id } : e)),
  }
}
