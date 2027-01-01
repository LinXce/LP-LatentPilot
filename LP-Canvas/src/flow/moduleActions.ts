import { doc, edit, focus, readonly, select } from './editor'
import { notify, specs } from '../client'
import type { Block } from './types'
import { expandParts, mergeParts } from './modules'
import { layout } from './visual'
import { example } from './graph'

export function toggleParts(host: Block, merge: boolean, only?: string) {
  if (readonly.value) return
  try {
    const change = (merge ? mergeParts : expandParts)(doc.value, host, specs.value, only)
    // Reflow only a stock or explicitly auto-arranged single task. Freehand
    // layouts, multi-branch graphs and user-created groups stay in place.
    const w = doc.value
    if (w.nodes.filter((n) => n.kind === 'train').length === 1 && !w.nodes.some((n) => n.group)) {
      const samePositions = (nodes: Block[]) =>
        nodes.length === w.nodes.length &&
        nodes.every((n, i) => n.kind === w.nodes[i].kind && n.x === w.nodes[i].x && n.y === w.nodes[i].y)
      if (samePositions(layout(w)) || (w.nodes.length === 6 && samePositions(example().nodes)))
        change.nodes = layout({ ...w, ...change })
    }
    if (!edit(change)) return
    select(host.id)
    focus.value = { fit: true }
  } catch (error) {
    notify(error)
  }
}
