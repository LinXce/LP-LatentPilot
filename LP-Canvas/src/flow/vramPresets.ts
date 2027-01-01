import { tx } from '../i18n/core.ts'
import { branchIndex, users } from './branches.ts'
import { selection } from './graph.ts'
import { effective, parts } from './modules.ts'
import { fieldOwner } from './preparation.ts'
import { providers } from './valueLinks.ts'
import type { Block, Params, Snapshot, Workflow } from './types.ts'

export const budgetKey = 'runtime.vram_budget_gib'
export const tiers = {
  g24: { label: '24 GB', budget: 21, reserve: 4.5 },
  g16: { label: '16 GB', budget: 13, reserve: 4.5 },
  g8: { label: '8 GB', budget: 6, reserve: 3.5 },
  g4: { label: '4 GB', budget: 2.75, reserve: 1.625 },
} as const
export type Tier = keyof typeof tiers
export const tierIds = Object.keys(tiers) as Tier[]
const emaKey = 'training.ema_device'
const isMoss = (base: string) => base === 'moss_image_base' || base === 'moss_image_sft'

// A tier is a batch edit of native fields, never a second source of truth.
// The reserve is included in the budget. In particular, leaving 4 GB must
// re-enable the automatic activation cache instead of keeping zero.
function placement(base: string, depth: number, id: Tier): Params {
  const { budget, reserve } = tiers[id]
  const small = id === 'g4'
  const cacheAttention = id === 'g8' && isMoss(base)
  return {
    [budgetKey]: budget,
    'runtime.auto_offload': true,
    'runtime.offload_blocks': small ? depth : cacheAttention ? Math.min(32, depth) : 0,
    'runtime.train_reserve_gib': cacheAttention ? 2.75 : reserve,
    'runtime.activation_offload': small,
    'runtime.activation_cache_mib': small ? 0 : -1,
    'runtime.vae_tiling': true,
  }
}
const emaDevice = (id: Tier) => (id === 'g4' || id === 'g8' ? 'cpu' : 'device')
const managedKeys = Object.keys(placement('moss_image_base', 42, 'g16'))

// A control can blur just before another one changes. Resolve both reads and
// edits against the same revision, including nodes supplied by Vue proxies.
export function vramContext(w: Workflow, host: Block, snapshot: Snapshot) {
  const { nodes: specs, features } = snapshot.capabilities
  const runtime = branchIndex(w).byId.get(host.id)
  if (
    !runtime ||
    runtime.kind !== 'runtime' ||
    specs.runtime?.version !== runtime.version ||
    !features.includes('vram_budget')
  )
    return
  const [base, method] = selection(w, runtime)
  const fields = snapshot.catalogs[base + '/' + method]?.fields
  const depth = fields?.['runtime.offload_blocks']?.maximum
  if (!depth || !fields || !managedKeys.every((k) => fields[k])) return
  return { runtime, base, fields, depth, specs }
}

export function vramState(w: Workflow, host: Block, snapshot: Snapshot) {
  const context = vramContext(w, host, snapshot)
  if (!context) return
  const { runtime, base, fields, depth, specs } = context
  const values = effective(w, runtime, specs)
  const targets = users(w, runtime.id)
  const sources = providers(w, runtime)
  const ema = new Set<Block>()
  let blocked = ''
  if ((values['runtime.device'] ?? fields['runtime.device']?.default) !== 'cuda')
    blocked = tx('显存档位仅用于 CUDA。')
  else if (values['runtime.low_vram']) blocked = tx('请先关闭极低显存模式。')
  else if (managedKeys.some((k) => sources.has(k)))
    blocked = tx('档位参数已接入共享值，请在来源节点调整或先断开连线。')
  else if (targets.some((t) => selection(w, t)[0] !== base))
    blocked = tx('此节点连接了不同底模，请先为当前分支复制训练加速。')
  if (!blocked && isMoss(base)) {
    for (const task of targets) {
      if (parts(w, task, specs).some((p) => p.kind === 'ema' && p.invalid)) {
        blocked = tx('请先检查 EMA 节点的连线。')
        break
      }
      if (!(Number(effective(w, task, specs)['training.ema_window']) > 0)) continue
      const owner = fieldOwner(w, task, emaKey, specs)
      if (owner.kind === 'value' || users(w, owner.id).some((other) => !targets.includes(other))) {
        blocked = tx('EMA 设备由共享参数或其他分支控制，请先拆分或断开对应连线。')
        break
      }
      ema.add(owner)
    }
  }
  const budget = Number(values[budgetKey] ?? 0)
  const tier = tierIds.find(
    (id) =>
      tiers[id].budget === budget &&
      Object.entries(placement(base, depth, id)).every(
        ([key, value]) => (values[key] ?? fields[key].default) === value,
      ) &&
      [...ema].every((owner) => (owner.params[emaKey] ?? fields[emaKey]?.default) === emaDevice(id)),
  )
  const draft = 'vram_' + base
  const choice: Tier | 'auto' | 'custom' = tier ?? (budget === 0 ? 'auto' : 'custom')
  return {
    runtime,
    base,
    depth,
    ema,
    blocked,
    compactBlocked: values['training.gradient_checkpointing'] === false,
    draft,
    canRestore: !!runtime.drafts?.[draft],
    choice,
  }
}

// Capture only the affected keys. Preserve edits to unrelated settings, other
// model drafts and all connections. One editor revision includes EMA placement.
export function applyVram(w: Workflow, host: Block, snapshot: Snapshot, choice: string): Block[] {
  const state = vramState(w, host, snapshot)
  if (!state || state.blocked || choice === state.choice) return w.nodes
  const { runtime, draft, ema, base, depth, canRestore } = state
  const fixed = tierIds.find((id) => id === choice)
  if (fixed === 'g4' && state.compactBlocked) return w.nodes
  if (!fixed && choice !== 'auto' && !(choice === 'restore' && canRestore)) return w.nodes
  return w.nodes.map((n) => {
    if (n !== runtime && !ema.has(n)) return n
    const keys = n === runtime ? managedKeys : [emaKey]
    const params = { ...n.params }
    const drafts = { ...n.drafts }
    if (fixed) {
      if (!canRestore || !drafts[draft] || state.choice === 'custom' || state.choice === 'auto') {
        drafts[draft] = Object.fromEntries(
          keys.filter((k) => Object.hasOwn(params, k)).map((k) => [k, params[k]]),
        )
      }
      const settings = n === runtime ? placement(base, depth, fixed) : { [emaKey]: emaDevice(fixed) }
      Object.assign(params, settings)
    } else {
      const original = drafts[draft]
      if (original) {
        for (const key of keys) {
          if (Object.hasOwn(original, key)) params[key] = original[key]
          else delete params[key]
        }
        delete drafts[draft]
      } else if (n === runtime && state.choice !== 'custom') {
        // Legacy exported presets contain native values but no local drafts.
        for (const key of keys) delete params[key]
        params['runtime.auto_offload'] = true
        params['runtime.vae_tiling'] = true
      }
      if (choice === 'auto' && n === runtime) delete params[budgetKey]
    }
    const next = { ...n, params }
    if (Object.keys(drafts).length) next.drafts = drafts
    else delete next.drafts
    return next
  })
}
