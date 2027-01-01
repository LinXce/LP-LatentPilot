import { tx } from '../i18n/core.ts'
import { branchIndex } from './branches.ts'
import { effective } from './modules.ts'
import { branchCatalog, offline } from './graph.ts'
import { modelProfile } from './layers.ts'
import type { Block, Workflow, Snapshot } from './types.ts'

export const inheritedKeys = ['lora.rank', 'lora.alpha', 'training.learning_rate']
const stageDefaults = [
  'training.learning_rate',
  'training.schedule',
  'training.warmup_steps',
  'training.warmup_ratio',
]
export function inherits(n: Block, key: string) {
  return (
    (n.kind === 'layer_group' && inheritedKeys.includes(key)) ||
    (n.kind === 'train_stage' && stageDefaults.includes(key))
  )
}

function inheritedDefault(w: Workflow, node: Block, key: string, snapshot: Snapshot) {
  return branchCatalog(w, node, snapshot).fields[key]?.default
}

// One shared strategy can feed several adapters and training targets.
export function inherited(w: Workflow, n: Block, key: string, snapshot: Snapshot = offline) {
  if (!inherits(n, key) || !inheritedKeys.includes(key)) return []
  const { outgoing, incoming, byId, targets } = branchIndex(w)
  const rates = key === 'training.learning_rate'
  const parents = rates
    ? (targets.get(n.id) ?? []).map((task) => {
        const optimizer = byId.get(incoming.get(task.id)?.find((e) => e.port === 'optimizer')?.source ?? '')
        const values = optimizer && effective(w, optimizer)
        return (
          values?.[key] ??
          (values?.['training.optimizer'] === 'prodigy' ? 1 : inheritedDefault(w, task, key, snapshot))
        )
      })
    : (outgoing.get(n.id) ?? [])
        .filter((e) => e.port === 'group')
        .flatMap((e) => {
          const host = byId.get(e.target)
          if (!host) return []
          const source = effective(w, host)
          const base = Number(source[key] ?? inheritedDefault(w, host, key, snapshot))
          const ranks = source['lora.block_ranks']
          if (key !== 'lora.rank' || !Array.isArray(ranks) || !ranks.length) return [base]
          const selected = effective(w, n)['lora.blocks']
          const blocks =
            Array.isArray(selected) && selected.length
              ? selected.map(Number)
              : Array.from({ length: modelProfile(w, host, snapshot)?.depth ?? ranks.length }, (_, i) => i)
          return blocks.map((id) => Number(ranks[id] || base))
        })
  return [...new Set(parents.map(Number).filter(Number.isFinite))]
}
export function fallback(w: Workflow, n: Block, key: string, snapshot: Snapshot = offline) {
  if (n.kind === 'train_stage' && key !== 'training.learning_rate') return tx('随优化器')
  const vals = inherited(w, n, key, snapshot)
  if (key === 'lora.rank' && vals.length > 1)
    return tx('继承 {0}–{1}', Math.min(...vals), Math.max(...vals))
  return vals.length === 1 ? tx('继承 {0}', vals[0]) : vals.length ? tx('随训练分支') : tx('连接后继承')
}

export function selectionValues(w: Workflow, n: Block, snapshot: Snapshot = offline) {
  const values = effective(w, n)
  if (n.kind === 'adapter' && values['components.adapter'] === 'loha' && !('loha.rank' in values)) {
    const rank = inheritedDefault(w, n, 'loha.rank', snapshot)
    return rank === undefined ? values : { ...values, 'loha.rank': rank }
  }
  if ('lora.rank' in values) return values
  if (
    n.kind === 'new_lora' ||
    (n.kind === 'adapter' && (values['components.adapter'] ?? 'lora') === 'lora')
  ) {
    const rank = inheritedDefault(w, n, 'lora.rank', snapshot)
    return rank === undefined ? values : { ...values, 'lora.rank': rank }
  }
  if (!['layer_group', 'layers'].includes(n.kind)) return values
  const { outgoing, byId } = branchIndex(w)
  const parents = n.kind === 'layer_group' ? [n] : (outgoing.get(n.id) ?? []).map((e) => byId.get(e.target))
  // Preview the full table while dragging, including layers outside the old
  // selection. A shared selector may only show one unambiguous estimate.
  for (const parent of parents) {
    if (!parent || (effective(w, parent)['lora.rank'] != null && parent.kind === 'layer_group')) continue
    const hosts =
      parent.kind === 'layer_group'
        ? (outgoing.get(parent.id) ?? []).map((e) => byId.get(e.target))
        : [parent]
    for (const host of hosts) {
      if (!host) continue
      const source = effective(w, host)
      const table = source['lora.block_ranks']
      if (!Array.isArray(table) || !table.length) continue
      if (parents.length > 1 || hosts.length > 1) return values
      const base = source['lora.rank'] ?? inheritedDefault(w, host, 'lora.rank', snapshot)
      return { ...values, 'lora.rank': base, 'lora.block_ranks': table, 'lora.dora': !!source['lora.dora'] }
    }
  }
  const ranks = new Set(
    parents.flatMap((parent) => {
      if (!parent) return []
      const rank = effective(w, parent)['lora.rank']
      if (rank !== undefined) return [Number(rank)]
      return parent.kind === 'new_lora'
        ? [Number(inheritedDefault(w, parent, 'lora.rank', snapshot))]
        : inherited(w, parent, 'lora.rank', snapshot)
    }),
  )
  ranks.delete(NaN)
  return ranks.size === 1 ? { ...values, 'lora.rank': [...ranks][0] } : values
}
