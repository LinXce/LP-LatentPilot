import { branchIndex, isolate, users } from './branches.ts'
import { fieldOwner } from './preparation.ts'
import { selection } from './graph.ts'
import { effective } from './modules.ts'
import type { Block, Params, Snapshot, Workflow } from './types.ts'

export const fieldsForTuning = [
  'auto_offload',
  'activation_cache_mib',
  'activation_offload',
  'weight_prefetch',
  'prefetch_batches',
  'attention_backend',
  'compute_mode',
  'nvfp4_backward',
  'ffn_gate_cache',
] as const

export const strategies = {
  current: '当前设置',
  prefetch: '批次预读',
  placement: '自动卸载',
  transfer: '激活卸载',
  activations: '激活缓存',
  overlap: '关闭权重预取',
  attention: '注意力后端',
  bf16: 'BF16 加速',
  nvfp4: 'NVFP4 反向',
  midpoint: '缩减激活缓存',
  gates: '关闭门控缓存',
  prefetch_on: '启用权重预取',
  combined: '组合方案',
}
export type Strategy = keyof typeof strategies
interface BucketCase {
  bucket: number[]
  batch: number
  batches: number
  text_tokens?: number | null
}
interface BucketResult extends BucketCase {
  it_per_sec: number
  images_per_sec: number
  min_ms: number
  max_ms: number
}
export interface Trial {
  segments?: BucketResult[]
  id: Strategy
  changes: Params
  error?: string
  inactive?: string
  it_per_sec?: number
  median_it_per_sec?: number
  nvfp4_calls?: number
  activation_mib?: number
  gates?: number
  execution?: Record<string, number>
  muon_compact_calls?: number
  attention?: Record<string, number>
  prefetch?: boolean
  images_per_sec?: number
  peak_allocated_mib?: number
  peak_reserved_mib?: number
  setup_seconds?: number
}
export interface Tuning {
  id: string
  phase: 'starting' | 'checking' | 'latents' | 'text' | 'testing' | 'complete' | 'failed' | 'canceled'
  target: string
  read?: number
  total?: number
  error?: string
  machine?: { device: 'cuda' | 'cpu'; name: string; threads?: number; total_mib?: number }
  work?: {
    multi_bucket?: boolean
    segments?: BucketCase[]
    covered_batches?: number
    total_batches?: number
    bucket: number[]
    batch: number
    accumulation: number
    requested_accumulation: number
    warmup: number
    measured: number
  }
  index?: number
  count?: number
  candidate?: Strategy
  step?: number
  steps?: number
  cached?: boolean
  measured_at?: number
  optimized?: boolean
  optimizing?: boolean
  extra_candidates?: number
  results?: Trial[]
  original?: Params
  budget_gib?: number
  recommended?: Strategy | null
}
export function tuningContext(w: Workflow, host: Block, snapshot: Snapshot) {
  const targets = users(w, host.id)
  const target = targets.find((t) => t.id === w.target) ?? (targets.length === 1 ? targets[0] : undefined)
  const [base, method] = selection(w, host)
  const fields = snapshot.catalogs[base + '/' + method]?.fields
  const values = effective(w, host, snapshot.capabilities.nodes)
  const setting = (k: string) => values[k] ?? fields?.[k]?.default
  const mode = setting('runtime.compute_mode')
  const cuda = setting('runtime.device') === 'cuda'
  return {
    target,
    cuda,
    mode,
    canOptimize:
      cuda &&
      (mode === 'fast_int8' || mode === 'fast_bf16') &&
      !setting('runtime.low_vram') &&
      snapshot.capabilities.features.includes('adaptive_tuning'),
    multiBucket: snapshot.capabilities.features.includes('multi_bucket_tuning'),
    fast: cuda && mode === 'deterministic' && setting('training.precision') === 'bf16',
    fourBit:
      cuda &&
      !!fields?.['runtime.nvfp4_backward'] &&
      mode === 'fast_int8' &&
      setting('runtime.kernel_mode') !== 'legacy' &&
      !setting('runtime.nvfp4_backward'),
    budget: cuda && !setting('runtime.low_vram') ? Number(setting('runtime.vram_budget_gib')) : 0,
    reason: target
      ? ''
      : targets.length
        ? '请先选中使用这份运行资源的训练任务。'
        : '请先将运行资源接入训练任务。',
  }
}

export function applyTrial(w: Workflow, host: Block, target: string, snapshot: Snapshot, trial: Trial) {
  if (trial.error || trial.inactive || !trial.it_per_sec || !Object.keys(trial.changes).length)
    throw Error('没有可应用的设置')
  if (!users(w, host.id).some((t) => t.id === target)) throw Error('训练分支已变化，请重新测速')
  let next = { ...w, target }
  let isolated = false
  const runtime = () => {
    const { parents, byId } = branchIndex(next)
    const link = parents.get(target)?.find((e) => e.port === 'runtime')
    const node = link && byId.get(link.source)
    if (!node || node.kind !== 'runtime') throw Error('请检查运行资源连线')
    return node
  }
  if (runtime().id !== host.id) throw Error('运行资源来源已变化，请重新测速')
  for (const [name, value] of Object.entries(trial.changes)) {
    if (!fieldsForTuning.some((k) => k === name) || Array.isArray(value)) throw Error('无法应用此测速参数')
    const key = 'runtime.' + name
    const owner = fieldOwner(next, runtime(), key, snapshot.capabilities.nodes)
    if (owner.kind === 'value') throw Error('参数由共享值提供，请在来源节点调整。')
    let id = owner.id
    if (users(next, id).length > 1) {
      const split = isolate(next, id)
      next = { ...next, nodes: split.nodes, edges: split.edges }
      id = split.selected
      isolated = true
    }
    // Do not restore unrelated inactive overrides when changing a compute mode.
    // The backend verifies all effective fields before we commit this edit.
    next = {
      ...next,
      nodes: next.nodes.map((n) => {
        if (n.id !== id) return n
        const edited = { ...n, params: { ...n.params, [key]: value } }
        if (n.inactive && key in n.inactive) {
          edited.inactive = { ...n.inactive }
          delete edited.inactive[key]
        }
        return edited
      }),
    }
  }
  return { nodes: next.nodes, edges: next.edges, isolated, runtime: runtime().id }
}
