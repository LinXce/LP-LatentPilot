import { tx, messageMap } from '../i18n/core.ts'
import { branchIndex, isolate, users } from './branches.ts'
import type { AccelerationPlan, MemorySaving } from './acceleration.ts'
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
  'moss_flash_varlen',
  'async_activation_offload',
  'compute_mode',
  'nvfp4_backward',
  'ffn_gate_cache',
  'int8_gemm',
  'lora_backward',
  'lokr_mix',
  'lokr_projection',
  'fp8_decode',
  'convrot',
  'norm_rope',
  'int8_decode',
  'moss_frozen_ffn',
  'moss_gate_gradient',
  'moss_residual_fusion',
  'moss_cache_policy',
  'moss_tile_order',
  'moss_lokr_backward',
  'moss_single_attention',
] as const

export const strategies = messageMap({
  current: '当前设置',
  prefetch: '批次预读',
  placement: '自动卸载',
  transfer: '激活卸载',
  activations: '激活缓存',
  overlap: '关闭权重预取',
  attention: '注意力后端',
  moss_frozen_ffn: '冻结前馈融合',
  moss_gate_gradient: '门控梯度编码',
  moss_residual_fusion: '残差读写融合',
  moss_tile_order: '变长矩阵分块',
  moss_lokr_backward: 'LoKr 因子反向',
  moss_single_attention: '单图注意力反向',
  moss_cache_qkv: '注意力优先',
  moss_cache_cost: '按重算成本',
  moss_cache_resident: '权重驻留优先',
  moss_cache_legacy: '原有投影缓存',
  moss_combined: 'MOSS 算子组合',
  moss_packed_replay: '变长注意力与投影缓存',
  moss_flash_varlen: '切换 Flash 变长注意力',
  async_activation_offload: '切换异步激活卸载',
  bf16: 'BF16 加速',
  nvfp4: 'NVFP4 反向',
  midpoint: '缩减激活缓存',
  gates: '关闭门控缓存',
  prefetch_on: '启用权重预取',
  combined: '组合方案',
  gemm_native: '原生 INT8 矩阵乘法',
  gemm_fused: '优先融合 INT8 矩阵乘法',
  backward_native: '原生 LoRA 输入梯度',
  lokr_mix_native: '原生 LoKr 因子混合',
  lokr_projection_native: '原生 LoKr 残差相加',
  norm_rope_native: '分步归一化与旋转',
  int8_decode_native: '原生 INT8 反量化',
  fp8_decode_native: '分块 FP8 解码',
  convrot_native: '分步 ConvRot 旋转',
})
export type Strategy = keyof typeof strategies | `batch_${number}`
export type BatchGoal = 'balanced' | 'memory' | 'throughput'
interface BatchPlan {
  batch: number
  accumulation: number
  steps_per_epoch: number
  dataset_stage_count?: number
  total_epochs?: number
  total_steps: number
  examples: number
  dropped: number
  partial: boolean
}
export function rerankBatch(job: Tuning, goal: BatchGoal): Tuning {
  const choices = job.batch_choices
  if (job.phase !== 'complete' || !job.work?.effective_batch || !choices || !Object.hasOwn(choices, goal))
    return job
  const choice = choices[goal]
  return { ...job, work: { ...job.work, goal }, recommended: choice?.id ?? null, saving: choice?.saving }
}

export function batchImpact(job?: Tuning, trial?: Trial) {
  const source = job?.work?.source_plan
  if (!source || !trial?.batch || !trial.accumulation || trial.id === 'current') return ''
  const diff = (title: string, before: number, after?: number) =>
    after == null || before === after ? '' : `${title} ${before} → ${after}`
  const batch = diff(
    tx('有效批量上限'),
    source.batch * source.accumulation,
    trial.batch * trial.accumulation,
  )
  // No single per-epoch count represents a run that changes data sources.
  if (source.dataset_stage_count && source.total_epochs) {
    return [
      batch,
      diff(tx('总轮次'), source.total_epochs, trial.total_epochs),
      diff(tx('总步数'), source.total_steps, trial.total_steps),
    ]
      .filter(Boolean)
      .join('，')
  }
  return [
    batch,
    diff(tx('每轮样本'), source.examples, trial.examples),
    diff(tx('每轮步数'), source.steps_per_epoch, trial.steps_per_epoch),
    diff(tx('总步数'), source.total_steps, trial.total_steps),
    diff(tx('每轮丢弃'), source.dropped, trial.dropped),
  ]
    .filter(Boolean)
    .join('，')
}
export interface Timeline {
  clock: 'cuda' | 'cpu'
  updates: number
  truncated: boolean
  mean_ms: Record<string, number>
}
export function strategyLabel(id: Strategy, effectiveBatch?: number, batch?: number) {
  if (effectiveBatch) {
    const size = batch ?? Number(id.slice(6))
    if (size) return size + ' × ' + effectiveBatch / size + (id === 'current' ? tx(' · 当前') : '')
  }
  return strategies[id as keyof typeof strategies] || id
}
interface BucketCase {
  preservation?: boolean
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
export interface Trial extends Partial<BatchPlan> {
  segments?: BucketResult[]
  id: Strategy
  changes: Params
  training?: Params
  timeline?: Timeline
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
  acceleration?: AccelerationPlan
  id: string
  phase: 'starting' | 'checking' | 'latents' | 'text' | 'testing' | 'complete' | 'failed' | 'canceled'
  target: string
  read?: number
  total?: number
  error?: string
  machine?: { device: 'cuda' | 'cpu'; name: string; threads?: number; total_mib?: number }
  work?: {
    effective_batch?: number
    source_plan?: BatchPlan
    goal?: BatchGoal
    skipped?: { batch: number; accumulation: number; reason: string }[]
    slider_mode?: 'paired' | 'text' | 'off'
    stage_scope?: 'all'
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
  original_training?: Params
  budget_gib?: number
  recommended?: Strategy | null
  batch_choices?: Partial<Record<BatchGoal, { id: Strategy; saving?: MemorySaving } | null>>
  selection_budget_mib?: number
  selection_strategy?: 'speed' | 'auto' | 'memory'
  saving?: MemorySaving | null
}
export function tuningContext(w: Workflow, host: Block, snapshot: Snapshot, plan?: AccelerationPlan) {
  const targets = users(w, host.id)
  const target = targets.find((t) => t.id === w.target) ?? (targets.length === 1 ? targets[0] : undefined)
  const [base, method] = selection(w, host)
  const fields = snapshot.catalogs[base + '/' + method]?.fields
  const values = effective(w, host, snapshot.capabilities.nodes)
  const train = target ? effective(w, target, snapshot.capabilities.nodes) : {}
  const total =
    Number(train['training.batch_size'] ?? 1) * Number(train['training.gradient_accumulation_steps'] ?? 1)
  const setting = (k: string) =>
    (k.startsWith('runtime.') ? plan?.changes[k.slice(8)] : undefined) ?? values[k] ?? fields?.[k]?.default
  const mode = setting('runtime.compute_mode')
  const cuda = setting('runtime.device') === 'cuda'
  return {
    target,
    cuda,
    mode,
    canBatch: target?.kind === 'train' && snapshot.capabilities.features.includes('batch_tuning'),
    canProfile: snapshot.capabilities.features.includes('timing_profile'),
    effectiveBatch: Number.isInteger(total) && total >= 2 && total <= 64 ? total : 4,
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
        ? tx('请先选中使用这份训练加速的训练任务。')
        : tx('请先将训练加速接入训练任务。'),
  }
}

export function applyTrial(
  w: Workflow,
  host: Block,
  target: string,
  snapshot: Snapshot,
  trial: Trial,
  plan?: AccelerationPlan,
) {
  if (
    trial.error ||
    trial.inactive ||
    !trial.it_per_sec ||
    !(Object.keys(trial.changes).length || Object.keys(trial.training ?? {}).length)
  )
    throw Error(tx('没有可应用的设置'))
  return applyChanges(w, host, target, snapshot, trial, plan)
}

/** Accept only a pair of batch fields. Estimates have no synthetic timing result. */
export function applyBatchSplit(
  w: Workflow,
  host: Block,
  target: string,
  snapshot: Snapshot,
  batch: number,
  accumulation: number,
) {
  return applyChanges(w, host, target, snapshot, {
    changes: {},
    training: { batch_size: batch, gradient_accumulation_steps: accumulation },
  })
}

function applyChanges(
  w: Workflow,
  host: Block,
  target: string,
  snapshot: Snapshot,
  trial: Pick<Trial, 'changes' | 'training'>,
  plan?: AccelerationPlan,
) {
  if (!users(w, host.id).some((t) => t.id === target)) throw Error(tx('训练分支已变化，请重新测速'))
  let next = { ...w, target }
  let isolated = false
  const runtime = () => {
    const { parents, byId } = branchIndex(next)
    const link = parents.get(target)?.find((e) => e.port === 'runtime')
    const node = link && byId.get(link.source)
    if (!node || node.kind !== 'runtime') throw Error(tx('请检查训练加速连线'))
    return node
  }
  if (runtime().id !== host.id) throw Error(tx('训练加速来源已变化，请重新测速'))
  if (plan) {
    if (plan.node !== host.id || plan.strategy !== host.acceleration)
      throw Error(tx('加速策略已变化，请重新测速'))
    if (users(next, host.id).length > 1) {
      const split = isolate(next, host.id)
      next = { ...next, nodes: split.nodes, edges: split.edges }
      isolated = true
    }
    const current = runtime()
    next = { ...next, nodes: next.nodes.map((n) => (n === current ? { ...n, acceleration: 'custom' } : n)) }
  }
  const catalog = snapshot.catalogs[selection(w, host).join('/')]?.fields
  // The strategy may have selected a value in a legacy kernel container.
  // Route both the baseline and the timed overrides to their actual owners.
  const edits: [string, Params][] = [
    ['runtime.', { ...plan?.changes, ...trial.changes }],
    ['training.', trial.training ?? {}],
  ]
  for (const [prefix, values] of edits)
    for (const [name, value] of Object.entries(values)) {
      const training = prefix === 'training.'
      const baseline =
        !Object.hasOwn(trial.changes, name) &&
        [
          'adaptive_cache',
          'adaptive_cache_policy',
          'auto_checkpoint',
          'kernel_mode',
          'ffn_chunk_rows',
          'vae_tiling',
        ].includes(name)
      const key = prefix + name
      const allowed = training
        ? ['batch_size', 'gradient_accumulation_steps'].includes(name) &&
          typeof value === 'number' &&
          Number.isInteger(value) &&
          value > 0 &&
          value <= (name === 'batch_size' ? 64 : 8)
        : baseline || fieldsForTuning.some((k) => k === name)
      if (!allowed || !catalog?.[key] || Array.isArray(value)) throw Error(tx('无法应用此测速参数'))
      const root = training ? next.nodes.find((n) => n.id === target && n.kind === 'train') : runtime()
      if (!root) throw Error(tx('找不到对应的训练任务'))
      const owner = fieldOwner(next, root, key, snapshot.capabilities.nodes)
      if (owner.kind === 'value') throw Error(tx('参数由共享值提供，请在来源节点调整。'))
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
