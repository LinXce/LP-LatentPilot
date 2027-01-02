import { branchIndex, targetFor } from './branches.ts'
import { before } from './graph.ts'
import { withValues } from './valueLinks.ts'
import type { Block, Catalog, Workflow } from './types.ts'

export function operatorScopes(method: string) {
  return method === 'lora' || method === 'lokr' ? [method, 'projection'] : [method]
}

export function operatorAdapter(key: string) {
  if (key === 'runtime.moss_gate_gradient' || key === 'runtime.moss_cache_policy') return 'projection'
  if (key.startsWith('runtime.lokr_') || key === 'runtime.moss_lokr_backward') return 'lokr'
  if (
    key.startsWith('runtime.lora_') ||
    key === 'runtime.ffn_chunk_rows' ||
    key === 'runtime.moss_int8_split'
  )
    return 'lora'
}

// A shared component follows the branch currently being inspected. A detached
// optimizer component can be configured for either family before it is wired.
export function optimizerFor(w: Workflow, n: Block, fields: Catalog['fields']) {
  const { outgoing, byId } = branchIndex(w)
  const edges = outgoing.get(n.id)?.filter((e) => e.port === 'muon_kernel')
  if (!edges?.length) return
  const selected = before(w, targetFor(w, n), 'optimizer')
  const owner =
    selected && edges.some((e) => e.target === selected.id) ? selected : byId.get(edges[0].target)
  if (owner) return withValues(w, owner)['training.optimizer'] ?? fields['training.optimizer']?.default
}

export function operatorFilter(w: Workflow, n: Block, fields: Catalog['fields']) {
  const adapter = fields['components.adapter']?.default
  const optimizer = n.kind === 'muon_kernel' ? optimizerFor(w, n, fields) : undefined
  return (key: string) => {
    if (n.kind === 'value') return true
    const method = operatorAdapter(key)
    if (method) return operatorScopes(String(adapter ?? 'lora')).includes(method)
    if (optimizer !== undefined) {
      if (key.startsWith('training.muon_')) return optimizer === 'muon'
      if (key === 'training.adamw_update') return optimizer === 'adamw'
    }
    return true
  }
}
