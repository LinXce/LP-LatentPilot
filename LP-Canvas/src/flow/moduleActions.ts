import { doc, edit, focus, readonly, select, jump } from './editor'
import { notify, snapshot, specs } from '../client'
import type { Block } from './types'
import { expandParts, mergeParts, exposeKernels } from './modules'
import { layout } from './visual'
import { example } from './graph'

export function toggleParts(host: Block, merge: boolean, only?: string) {
  if (readonly.value) return
  try {
    const w = doc.value
    const direct =
      host.kind === 'runtime' && only === 'kernels' && !merge
        ? exposeKernels(w, host, specs.value)
        : undefined
    if (direct?.nodes === w.nodes) return jump(direct.selected)
    const change =
      direct ??
      (merge
        ? mergeParts(w, host, specs.value, only, snapshot.value)
        : expandParts(w, host, specs.value, only))
    // Reflow only a stock or explicitly auto-arranged single task. Freehand
    // layouts, multi-branch graphs and user-created groups stay in place.
    if (w.nodes.filter((n) => n.kind === 'train').length === 1 && !w.nodes.some((n) => n.group)) {
      const samePositions = (nodes: Block[]) =>
        nodes.length === w.nodes.length &&
        nodes.every((n, i) => n.kind === w.nodes[i].kind && n.x === w.nodes[i].x && n.y === w.nodes[i].y)
      if (samePositions(layout(w)) || (w.nodes.length === 6 && samePositions(example().nodes)))
        change.nodes = layout({ ...w, ...change })
    }
    if (!edit({ nodes: change.nodes, edges: change.edges })) return
    if (only === 'prompts' && !merge) {
      const added = change.edges.find((e) => e.target === host.id && e.port === 'prompts')
      if (added) return jump(added.source, 'sample.prompts')
    }
    select(direct?.selected ?? host.id)
    focus.value = { fit: true }
  } catch (error) {
    notify(error)
  }
}
