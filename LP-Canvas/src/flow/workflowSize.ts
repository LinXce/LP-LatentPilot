import { tx } from '../i18n/core.ts'
import type { Workflow } from './types.ts'

export const workflowBytes = 2 * 1024 * 1024
export const graphLimits = { nodes: 1000, edges: 4000 } as const

// The same local v1 limits apply to imported graphs and proposed edits,
// including changes assembled before the editor sees the finished graph.
export function exceedsCapacity(nodeCount: number, edgeCount: number) {
  return nodeCount > graphLimits.nodes || edgeCount > graphLimits.edges
}

export function fitsWorkflow(raw: string) {
  // Each JS code unit takes at most three UTF-8 bytes. Avoid a buffer on ordinary edits.
  return (
    raw.length * 3 <= workflowBytes ||
    (raw.length <= workflowBytes && new TextEncoder().encode(raw).length <= workflowBytes)
  )
}

export function encodeWorkflow(w: Workflow, pretty = false) {
  if (pretty) {
    const formatted = JSON.stringify(w, null, 2)
    if (fitsWorkflow(formatted)) return formatted
  }
  const raw = JSON.stringify(w)
  if (!fitsWorkflow(raw)) throw new RangeError(tx('工作流超过 2 MiB，请精简或拆分后再保存'))
  return raw
}
