import { tx } from '../i18n/core.ts'
import { users } from '../flow/branches.ts'
import { before, modelChain } from '../flow/graph.ts'
import { effective } from '../flow/modules.ts'
import { capture } from '../library/bindings.ts'
import type { Block, Workflow } from '../flow/types.ts'
import type { WeightSource } from './state.ts'

// A weight may feed several runs. Use the active consumer, the single
// consumer, or leave the target unspecified if the choice is ambiguous.
export function inspectionSource(w: Workflow, weights: Block): WeightSource {
  const file = effective(w, weights)['resume.weights']
  const source: WeightSource = { ref: typeof file === 'string' ? file : '' }
  const runs = users(w, weights.id)
  const run = runs.length === 1 ? runs[0] : runs.find((r) => r.id === w.target)
  const adapter = run && modelChain(w, run.id).adapter
  const base = adapter && before(w, adapter.id, 'base')
  if (!base || base.kind !== 'model') return source
  try {
    const model = capture(w, base, 'model')
    const dirs = model['model.search_dirs']
    if (model['model.root'] || model['model.transformer'] || (Array.isArray(dirs) && dirs.length)) {
      return { ...source, model, reference: 'local', title: run?.label || base.label || tx('当前训练分支') }
    }
  } catch {
    // Incomplete component wiring must not block checking the file itself.
  }
  return source
}
