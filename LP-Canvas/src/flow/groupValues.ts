import { branchIndex } from './branches.ts'
import { effective } from './modules.ts'
import type { Block, Workflow } from './types.ts'

export const inheritedKeys = ['lora.rank', 'lora.alpha', 'training.learning_rate']

// One shared strategy can feed several adapters and training targets.
export function inherited(w: Workflow, n: Block, key: string) {
  if (n.kind !== 'layer_group' || !inheritedKeys.includes(key)) return []
  const { outgoing, incoming, byId, targets } = branchIndex(w)
  const rates = key === 'training.learning_rate'
  const parents = rates
    ? (targets.get(n.id) ?? []).map((t) =>
        byId.get(incoming.get(t.id)?.find((e) => e.port === 'optimizer')?.source ?? ''),
      )
    : (outgoing.get(n.id) ?? []).filter((e) => e.port === 'group').map((e) => byId.get(e.target))
  return [
    ...new Set(parents.map((host) => Number((host && effective(w, host)[key]) ?? (rates ? 0.0001 : 16)))),
  ]
}
export function fallback(w: Workflow, n: Block, key: string) {
  const vals = inherited(w, n, key)
  return vals.length === 1 ? '继承 ' + vals[0] : vals.length ? '随训练分支' : '连接后继承'
}

export function selectionValues(w: Workflow, n: Block) {
  const values = effective(w, n)
  if (!['layer_group', 'layers'].includes(n.kind) || 'lora.rank' in values) return values
  const { outgoing, byId } = branchIndex(w)
  const parents = n.kind === 'layer_group' ? [n] : (outgoing.get(n.id) ?? []).map((e) => byId.get(e.target))
  const ranks = new Set(
    parents.flatMap((parent) => {
      if (!parent) return []
      const rank = effective(w, parent)['lora.rank']
      if (rank !== undefined) return [Number(rank)]
      return parent.kind === 'new_lora' ? [16] : inherited(w, parent, 'lora.rank')
    }),
  )
  return ranks.size === 1 ? { ...values, 'lora.rank': [...ranks][0] } : values
}
