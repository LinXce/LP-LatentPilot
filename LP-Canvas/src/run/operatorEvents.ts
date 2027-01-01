import type { EventRow } from './protocol.ts'
import { display } from '../flow/labels.ts'

export const operatorNames: Record<string, string> = {
  int8_gemm: 'INT8 矩阵融合',
  nvfp4_backward: 'NVFP4 冻结层反向',
  lora_backward: 'LoRA 输入梯度',
  lokr_mix: 'LoKr 因子混合',
  lokr_projection: 'LoKr 残差融合',
  muon_update: 'Muon 分组更新',
  weight_prefetch: '权重预取',
  attention: '注意力',
  lora_forward: 'LoRA 上投影',
  norm_rope: 'Q/K 归一化和旋转',
  ffn_chunks: '前馈分块',
  ffn_gate: '门控缓存',
  int8_decode: 'INT8 反量化',
}
const reasons: Record<string, string> = {
  mismatch: '数值校验未通过',
  shape_policy: '形状策略',
  factor: '分解因子',
  rank: '秩',
  rows: '输入行数',
  dropout: '启用了 Dropout',
  addmm: '保留 addmm',
  layout: '数据布局',
  rotation: '旋转格式',
  compiler: '编译不可用',
  limit: '校验数量上限',
  device: '设备条件',
  budget: '预算不足',
  cpu: 'CPU 训练',
  mode: '计算模式',
  legacy: '原有算子',
  model: '底模',
  adapter: '微调算法',
  optimizer: '优化器',
  unbatched: '未分组',
  disabled: '已关闭',
  forward_disabled: '前向融合已关闭',
}
export const stages: Record<string, string> = {
  prepare: '更新准备',
  data: '数据与传输',
  forward: '前向',
  backward: '反向',
  clip: '梯度裁剪',
  optimizer: '优化器',
  paged_update: '分页更新',
  ema: 'EMA',
  finish: '更新收尾',
}
interface Operator {
  used?: number
  calls?: number
  fused_projections?: number
  fallbacks?: Record<string, number>
  mismatch_shapes?: { rows: number; columns: number; rank: number }[]
  preference?: string
  observed?: Record<string, number>
  probes?: number
  aligned_queries?: number
  short_sequences?: number
  initial_blocks?: number
  selected_blocks?: number
  prefetched_blocks?: number
  hits?: number
  reused?: number
  discarded?: number
}
export type OperatorEvent = EventRow & {
  candidates?: Record<string, string>
  operators?: Record<string, Operator>
  operator?: string
  reason?: string
  mean_ms?: Record<string, number>
  updates?: number
  skipped?: number
  overlapped_ema_steps?: number
  truncated?: boolean
  clock?: string
  rows?: number
  blocks?: number
  projections?: number
  max_bytes?: number
}
type Report = { title: string; lines: string[] }
const entries = (obj: Record<string, number> = {}) =>
  Object.entries(obj).filter(([, value]) => Number.isFinite(value))
function detail(key: string, op: Operator) {
  if (key === 'attention') {
    const observed = entries(op.observed).map(([backend, n]) => display(backend) + ' × ' + n)
    return (
      '优先级 ' +
      display(op.preference) +
      ' · ' +
      (observed.length ? '抽样 ' + observed.join('、') : '没有抽样记录') +
      (op.aligned_queries ? ' · 查询补齐 ' + op.aligned_queries + ' 次' : '') +
      (op.short_sequences ? ' · 短文本调度 ' + op.short_sequences + ' 次' : '')
    )
  }
  if (key === 'weight_prefetch') {
    if (op.prefetched_blocks != null)
      return (
        '预取 ' +
        op.prefetched_blocks +
        ' 层 · 卸载 ' +
        op.initial_blocks +
        ' → ' +
        op.selected_blocks +
        ' 层'
      )
    return (
      '投影命中 ' +
      (op.hits ?? 0) +
      ' 次 · 复用 ' +
      (op.reused ?? 0) +
      ' 次 · 丢弃 ' +
      (op.discarded ?? 0) +
      ' 次'
    )
  }
  const reasonsUsed = entries(op.fallbacks).map(
    ([reason, count]) => (reasons[reason] ?? reason) + ' ' + count,
  )
  const samples = Array.isArray(op.mismatch_shapes)
    ? op.mismatch_shapes
        .slice(0, 3)
        .filter((s) => [s?.rows, s?.columns, s?.rank].every((n) => Number.isSafeInteger(n) && n > 0))
        .map((s) => s.rows + '×' + s.columns + ' (Rank ' + s.rank + ')')
    : []
  return (
    (key === 'nvfp4_backward' ? '四位计算 ' : '融合 ') +
    (op.used ?? 0) +
    ' / ' +
    (op.calls ?? 0) +
    ' 次' +
    (key === 'lokr_mix' && op.fused_projections != null
      ? ' · 残差融合 ' + op.fused_projections + ' 次'
      : '') +
    (reasonsUsed.length ? ' · 回退 ' + reasonsUsed.join('、') : '') +
    (samples.length ? ' · 校验回退示例 ' + samples.join('、') : '')
  )
}
export function operatorReport(e: OperatorEvent): Report | undefined {
  if (e.event === 'kernel_dispatch' && e.operators) {
    const lines = Object.entries(e.operators)
      .filter(([, op]) => op && typeof op === 'object')
      .map(([key, op]) => (operatorNames[key] ?? key) + '　' + detail(key, op))
    return { title: '算子实测 · ' + lines.length + ' 项执行记录', lines }
  }
  if (e.event === 'kernel_plan' && e.candidates) {
    const options = Object.entries(e.candidates)
    const active = options.filter(([, state]) => state === 'candidate').length
    return {
      title: '候选算子 · ' + active + ' / ' + options.length + ' 项可尝试',
      lines: options.map(
        ([key, state]) =>
          (operatorNames[key] ?? key) +
          '　' +
          (state === 'candidate' ? '待运行时判断' : (reasons[state] ?? state)),
      ),
    }
  }
  if (e.event === 'kernel_profile') {
    const stats = e.truncated ? [] : entries(e.mean_ms)
    const lines = stats.map(([name, ms]) => (stages[name] ?? name) + '　' + ms.toFixed(2) + ' ms')
    if (e.overlapped_ema_steps)
      lines.push(
        '全程有 ' + e.overlapped_ema_steps + ' 次 CPU EMA 与前向重叠，EMA 耗时只反映主计算流上的等待。',
      )
    const frame = e.truncated
      ? '采集达到上限，省略均值'
      : !stats.length
        ? '预热后无完整更新'
        : (e.clock === 'cuda' ? 'CUDA' : 'CPU') + ' · ' + e.updates + ' 次更新均值'
    return { title: '训练阶段计时 · ' + frame, lines }
  }
  if (e.event === 'kernel_fallback' && e.operator && e.reason)
    return {
      title:
        (operatorNames[e.operator] ?? e.operator) + ' · 沿用原有实现 · ' + (reasons[e.reason] ?? e.reason),
      lines: [],
    }
  if (e.event === 'ffn_chunks' && e.rows)
    return { title: '前馈分块 · 每块目标上限 ' + e.rows + ' 行', lines: [] }
  if (e.event === 'ffn_summary' && e.rows && e.blocks != null)
    return { title: '前馈分块 · 实际分块 ' + e.blocks + ' 次 · 每块目标上限 ' + e.rows + ' 行', lines: [] }
  if (e.event === 'projection_prefetch' && e.projections && e.max_bytes)
    return {
      title:
        '投影预取 · ' + e.projections + ' 个投影 · 工作区 ' + (e.max_bytes / 2 ** 20).toFixed(1) + ' MiB',
      lines: [],
    }
}
