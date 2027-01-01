import { tx } from '../i18n/core.ts'
import { before, link, newBlock } from '../flow/graph.ts'
import { users } from '../flow/branches.ts'
import { placementKeys, updateMode } from '../flow/conditional.ts'
import { fieldOwner } from '../flow/preparation.ts'
import type { Block, Spec, Workflow } from '../flow/types.ts'

export type RecoveryMode = 'state' | 'weights' | 'copy'
export interface RecoveryChange {
  key:
    | 'training.learning_rate'
    | 'runtime.low_vram'
    | 'runtime.cache_dir'
    | 'runtime.auto_offload'
    | 'training.gradient_checkpointing'
    | 'runtime.ffn_chunk_rows'
    | 'training.batch_size'
    | 'runtime.vae_encode_cpu'
    | 'runtime.vae_batch_size'
    | 'runtime.text_encoder_batch_size'
  value: string | number | boolean
  label: string
  restart: boolean
}
export type Advice = {
  kind: string
  title: string
  help: string
  evidence?: string
  change?: RecoveryChange
  stage?: string
  alternatives?: RecoveryChange[]
  from_state?: boolean
  resume_check?: { id: string | null; step?: number; skipped: number[] }
}

// Apply only to the derived branch. Do not silently overwrite a shared value,
// another task's settings, or the identity of an exact checkpoint restore.
export function repairDraft(w: Workflow, specs: Record<string, Spec>, change: RecoveryChange) {
  const { key, value } = change
  const lr = key === 'training.learning_rate' && typeof value === 'number' && value >= 1e-12 && value <= 1
  const cache = key === 'runtime.cache_dir' && typeof value === 'string' && value.startsWith('@')
  const vram = key === 'runtime.low_vram' && value === true
  const batch =
    key === 'training.batch_size' &&
    typeof value === 'number' &&
    Number.isInteger(value) &&
    value >= 1 &&
    value <= 32
  const compute =
    (['runtime.auto_offload', 'training.gradient_checkpointing', 'runtime.vae_encode_cpu'].includes(key) &&
      value === true) ||
    (key === 'runtime.ffn_chunk_rows' && value === 512) ||
    (['runtime.vae_batch_size', 'runtime.text_encoder_batch_size'].includes(key) && value === 1)
  if (!lr && !cache && !vram && !batch && !compute) throw Error(tx('此项调整需要手动核对。'))
  if (!cache && before(w, w.target, 'initial')?.kind === 'state')
    throw Error(tx('完整续训需要保留原训练设置。可改用权重初始化。'))
  const kind = lr ? 'optimizer' : batch ? 'train' : 'runtime'
  const target = w.nodes.find((n) => n.id === w.target && n.kind === 'train')
  if (!target || specs[kind]?.version !== 1) throw Error(tx('请先核对训练任务。'))
  const host = batch ? target : before(w, w.target, kind)
  let draft = w
  let owner: Block
  if (host) {
    const fields = vram ? [key, ...placementKeys] : [key]
    owner = fieldOwner(w, host, key, specs)
    if (
      host.kind !== kind ||
      (owner.kind !== kind && !specs[owner.kind]?.module?.fields.includes(key)) ||
      users(w, owner.id).length !== 1 ||
      fields.some((k) => fieldOwner(w, host, k, specs).id !== owner.id)
    ) {
      throw Error(tx('此参数与其他节点共用，请先复制为新草稿并手动调整，避免影响其他分支。'))
    }
  } else {
    let y = target.y + 310
    const x = target.x - 310
    while (w.nodes.some((n) => Math.abs(n.x - x) < 290 && Math.abs(n.y - y) < 300)) y += 320
    owner = newBlock(kind, x, y)
    draft = { ...w, nodes: [...w.nodes, owner], edges: [...w.edges, link(owner.id, w.target, kind)] }
  }
  const updated = updateMode(owner.params, owner.inactive, key, value, owner.kind)
  const flow = {
    ...draft,
    nodes: draft.nodes.map((n) => (n.id === owner.id ? { ...owner, ...updated } : n)),
  }
  return { flow, focus: owner.id }
}
