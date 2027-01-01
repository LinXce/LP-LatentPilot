import { branchIndex } from './branches.ts'
import { valueInputIssue } from './graph.ts'
import type { Pin, Spec, Workflow } from './types.ts'

export type ValueInput = { connected: boolean; suggested: boolean }

// Preserve imported endpoints even when a field has since become unavailable.
// Only a wire from a parameter value can reveal additional inputs.
export function valueInputs(w: Workflow, specs: Record<string, Spec>, origin?: Pin) {
  const inputs = new Map<string, ValueInput>()
  for (const e of w.edges)
    if (e.port === 'value') inputs.set(e.target, { connected: true, suggested: false })
  if (origin?.side !== 'out' || origin.id !== 'value') return inputs
  const source = branchIndex(w).byId.get(origin.node)
  if (source?.kind !== 'value') return inputs
  for (const n of w.nodes) {
    if (!specs[n.kind]?.inputs.some((p) => p.id === 'value' && p.types.includes('value'))) continue
    if (!valueInputIssue(w, source, n, specs))
      inputs.set(n.id, { connected: inputs.has(n.id), suggested: true })
  }
  return inputs
}
