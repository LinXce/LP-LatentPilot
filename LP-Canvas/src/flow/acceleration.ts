import { tx, messageMap } from '../i18n/core.ts'
import { branchIndex } from './branches.ts'
import { updateMode } from './conditional.ts'
import { providers } from './valueLinks.ts'
import type { Block, Params, Spec, Workflow } from './types.ts'

export const policies = {
  get auto() {
    return tx('智能自动')
  },
  get speed() {
    return tx('速度优先')
  },
  get memory() {
    return tx('显存优先')
  },
  get precision() {
    return tx('精度优先')
  },
  get compatible() {
    return tx('兼容优先')
  },
  get custom() {
    return tx('自定义')
  },
} as const
export type Policy = keyof typeof policies
export const policyHints: Record<Policy, string> = messageMap({
  auto: '按显卡、底模和预算匹配本机测速。速度损失不超过 2% 时优先节省显存。',
  speed: '梯度重算设为自动时先尝试免重算，预算不足时复用部分激活。保留手动选择。',
  memory: '减少预取和缓存，按底模尝试卸载激活与前馈分块。保留批次和分辨率。',
  precision: '优先用 BF16 计算，避开额外的激活量化。保留底模存储和适配器精度。',
  compatible: '优先沿用原有算子，适合排查加速兼容性问题。',
  custom: '直接使用手动设置与引擎默认值。已连接的算子可单独调整。',
})
export interface MemorySaving {
  reference: string
  saved_mib: number
  rate_ratio: number
  median_ratio: number
  threshold: number
}

export function explainSaving(saving: MemorySaving) {
  const percent = (v: number) => {
    const n = Number(((v - 1) * 100).toFixed(1))
    return (n > 0 ? '+' : '') + n + '%'
  }
  const ref = saving.reference === 'current' ? tx('当前方案') : tx('速度方案')
  return tx(
    '同组对比{0}，已保留显存峰值少 {1} MiB，平均速度 {2}，中位速度 {3}。',
    ref,
    Math.round(saving.saved_mib),
    percent(saving.rate_ratio),
    percent(saving.median_ratio),
  )
}

export interface AccelerationPlan {
  node: string
  strategy: Policy
  source: 'rules' | 'history'
  machine: null | { name: string; capability: number[]; total_mib: number; free_mib: number }
  budget_mib: number
  model: string
  adapter: string
  device?: string
  mode: string
  locked: string[]
  changes: Params
  owners?: Record<string, string>
  operators: string[]
  candidates?: Record<string, string>
  reasons: string[]
  evidence?: {
    changes: Params
    saving?: MemorySaving
    repeats: number
    compared: number
    it_per_sec: number
    median_it_per_sec: number
    peak_reserved_mib: number
    measured_at: number
    multi_bucket: boolean
  }
}

export const policyOf = (n: Block): Policy => n.acceleration ?? 'custom'
// A legacy precision/kernels group may be shared. Its missing fields are
// resolved once per recipient and never stored on the editable component.
function hasPolicy(n: Block, w?: Workflow, bf16 = false): boolean {
  if (n.kind === 'runtime') return policyOf(n) !== 'custom' && (!bf16 || policyOf(n) !== 'compatible')
  if (!w || !['precision', 'kernels'].includes(n.kind)) return false
  const { outgoing, byId } = branchIndex(w)
  const expected = n.kind === 'kernels' ? 'precision' : 'runtime'
  return !!outgoing.get(n.id)?.some((e) => {
    const parent = byId.get(e.target)
    return parent?.kind === expected && e.port === n.kind && hasPolicy(parent, w, bf16)
  })
}
export const canFollowPolicy = (n: Block, key: string, w?: Workflow) =>
  (key === 'runtime.compute_mode' || key === 'runtime.kernel_mode' || key === 'runtime.adaptive_cache') &&
  hasPolicy(n, w)
export function policyChoice(n: Block, key: string, w?: Workflow) {
  if (!canFollowPolicy(n, key, w)) return
  return Object.hasOwn(n.params, key) ? 'manual' : 'follow'
}
export const followsPolicy = (n: Block, key: string, w?: Workflow) => policyChoice(n, key, w) === 'follow'

// Expose the compatible controls for editing. Only the service may decide if
// the card can actually run them. An implicit mode never enables INT8-only fields.
export const mayPlanBF16 = (w: Workflow, n: Block, p: Params) =>
  (n.kind === 'runtime' || n.kind === 'precision') &&
  p['runtime.compute_mode'] === undefined &&
  (p['runtime.device'] ?? 'cuda') === 'cuda' &&
  (p['training.precision'] ?? 'bf16') === 'bf16' &&
  hasPolicy(n, w, true)

export function changePolicy(w: Workflow, n: Block, next: Policy): Partial<Block> {
  if (n.kind !== 'runtime' || policyOf(n) === next) return {}
  const fixed = providers(w, n)
  if (
    branchIndex(w)
      .incoming.get(n.id)
      ?.some((e) => e.port === 'precision')
  )
    return { acceleration: next }
  const drafts = { ...n.drafts }
  let state = { params: { ...n.params }, inactive: { ...n.inactive } }
  const mode = 'runtime.compute_mode',
    kernel = 'runtime.kernel_mode'
  // An intentional precision/compatibility selection can replace a template's
  // inline mode. Restore it when leaving that strategy unless edited meanwhile.
  const previous = drafts.acceleration_mode
  if (previous) {
    for (const k of [mode, kernel])
      if (!fixed.has(k) && k in previous && state.params[k] === (k === mode ? 'fast_bf16' : 'legacy'))
        state = updateMode(state.params, state.inactive, k, previous[k], n.kind)
    delete drafts.acceleration_mode
  }
  const swap =
    next === 'precision' && state.params[mode] === 'fast_int8'
      ? mode
      : next === 'compatible' && state.params[kernel] && state.params[kernel] !== 'legacy'
        ? kernel
        : undefined
  if (swap && !fixed.has(swap)) {
    drafts.acceleration_mode = { [swap]: state.params[swap] }
    state = updateMode(state.params, state.inactive, swap, swap === mode ? 'fast_bf16' : 'legacy', n.kind)
  }
  return {
    acceleration: next,
    params: state.params,
    inactive: Object.keys(state.inactive).length ? state.inactive : undefined,
    drafts: Object.keys(drafts).length ? drafts : undefined,
  }
}

export const kernelKinds = ['lora_kernel', 'int8_kernel', 'ffn_kernel', 'attention_kernel', 'norm_kernel']
export const directOperators = [...kernelKinds, 'transfer']
export const directKernel = (kind: string) => kind !== 'transfer' && directOperators.includes(kind)

// The compact runtime can still have a legacy precision/kernels path. Direct
// operators refine inline fallbacks, never override another wire.
function operatorParents(w: Workflow, host: Block) {
  const { incoming, byId } = branchIndex(w)
  const child = (n: Block, kind: string) =>
    byId.get(incoming.get(n.id)?.find((e) => e.port === kind)?.source ?? '')
  const precision = child(host, 'precision')
  if (precision?.kind !== 'precision') return []
  const kernels = child(precision, 'kernels')
  return kernels?.kind === 'kernels' ? [precision, kernels] : [precision]
}
export function operatorSource(w: Workflow, host: Block) {
  return operatorParents(w, host).at(-1)
}
export function routeConflict(w: Workflow, runtime: Block, kind: string, fields: string[]) {
  if (runtime.kind !== 'runtime' || !directKernel(kind)) return false
  const { incoming, byId } = branchIndex(w)
  return operatorParents(w, runtime).some((parent) =>
    incoming
      .get(parent.id)
      ?.some(
        (e) =>
          e.port === kind ||
          (e.port === 'value' &&
            Object.keys(byId.get(e.source)?.params ?? {}).some((k) => fields.includes(k))),
      ),
  )
}

export function validateOperatorRoutes(w: Workflow, specs: Record<string, Spec>) {
  for (const host of w.nodes) {
    if (host.kind !== 'runtime') continue
    for (const e of branchIndex(w).incoming.get(host.id) ?? []) {
      if (routeConflict(w, host, e.port, specs[e.port]?.module?.fields ?? []))
        throw Error(tx('「{0}」已有连线，请仅保留一条算子路径', tx(specs[e.port].title)))
    }
  }
}
