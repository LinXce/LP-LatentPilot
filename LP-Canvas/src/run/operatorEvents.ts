import type { EventRow } from './protocol.ts'
import { display } from '../flow/labels.ts'

export const operatorNames: Record<string, string> = {
  int8_gemm: 'INT8 矩阵融合',
  int8_direct: '反向分块转置',
  int8_adapter_input: '合并 LoRA 输入梯度',
  int8_grouped: 'INT8 分组遍历',
  convrot: 'ConvRot',
  lora_down: 'LoRA 下投影',
  moss_input: 'MOSS 输入融合',
  moss_int8_split: 'MOSS 高值通道分离',
  moss_gate: 'SiTU 门控编码',
  moss_cache: 'MOSS 激活缓存',
  nvfp4_backward: 'NVFP4 冻结层反向',
  nvfp4_decode: 'NVFP4 底模解码',
  nvfp4_forward: 'NVFP4 补偿前向',
  lora_backward: 'LoRA 输入梯度',
  lora_nvfp4_inverse: 'ConvRot 逆旋转与 LoRA 梯度',
  lokr_mix: 'LoKr 因子混合',
  lokr_projection: 'LoKr 残差融合',
  muon_update: 'Muon 分组更新',
  adamw_update: 'AdamW 融合更新',
  fp8_decode: 'FP8 权重解码',
  fp8_gemm: 'FP8 矩阵乘法',
  grouped_gemm: '分组 INT8 矩阵乘法',
  weight_prefetch: '权重预取',
  attention: '注意力',
  lora_forward: 'LoRA 上投影',
  norm_rope: 'Q/K 归一化和旋转',
  ffn_chunks: '前馈分块',
  ffn_gate: '门控缓存',
  int8_decode: 'INT8 向量反量化',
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
  group: '旋转分组不支持',
  width: '通道宽度不支持',
  unrotated: '普通 INT8，底模无需旋转',
  unsupported: '底模的旋转分组或宽度不支持融合',
  compiler: '编译不可用',
  limit: '校验数量上限',
  device: '设备条件',
  budget: '预算不足',
  cpu: 'CPU 训练',
  mode: '当前计算模式不适用',
  legacy: '原有算子',
  model: '底模不支持',
  adapter: '微调算法不适用',
  optimizer: '优化器不适用',
  unbatched: '未分组',
  disabled: '已关闭',
  forward_disabled: '前向融合已关闭',
  gradient_unavailable: '独立输入梯度未通过校验',
  dora: 'DoRA 使用独立方向与幅度计算',
  adapter_precision: '适配器精度',
  gemm_disabled: 'INT8 矩阵融合已关闭',
  gemm_unavailable: 'INT8 投影不可用',
  gemm_fallback: 'INT8 投影回退，详见矩阵融合',
  no_chunks: '未触发前馈分块',
  within_limit: '微批行数未超过分块上限',
  chunked: '已选择前馈分块',
  checkpointing: '未启用梯度重算',
  cache: '未保留激活缓存',
  cache_shape: '因子与秩不适用门控缓存',
  targets: '未同时训练前馈的上下投影',
  no_gates: '没有可复用的门控缓存',
  no_transfer: '未启用权重预取',
  no_decode: '未启用独立向量反量化',
  no_fp8: '没有可解码的 FP8 投影',
  no_grouped: '没有 W4A8 或 W6A8 投影',
  gemm: '矩阵乘法在本机不可用',
  no_nvfp4: '没有可解码的 NVFP4 投影',
  decoder_unavailable: '快速解码不可用，按分块读取权重',
  packed_prefetch: '混合精度或极低显存下，NVFP4 按投影传输',
  no_rotation: '未启用 ConvRot 编码',
  not_observed: '未记录到调用',
}
export const operatorReason = (state: string) =>
  state === 'candidate' ? '待运行时判断' : Object.hasOwn(reasons, state) ? reasons[state] : state
const inverseNames: Record<string, string> = {
  nvfp4: 'NVFP4',
  int8_gemm: 'INT8 矩阵融合',
  decode: '反量化',
  native: '原计算',
}
export function rotationStatus(status?: string) {
  if (status === 'unrotated') return reasons.unrotated
  if (status && status !== 'ready' && Object.hasOwn(reasons, status))
    return 'ConvRot 沿用原计算（' + reasons[status] + '）'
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
interface Subset {
  used: number
  calls: number
  fallbacks?: Record<string, number>
}
interface Operator {
  status?: string
  nvfp4_inverse?: Subset
  grouped?: Subset & { sm?: number; l2_bytes?: number }
  direct_input?: Subset
  adapter_input?: Subset
  factor16_used?: number
  fused_queries?: number
  variable_calls?: number
  removed_keys?: number
  inverse?: Record<string, number>
  packed?: number
  shared?: number
  streamed?: number
  tile_rows?: number
  chunks?: number
  forward?: number
  backward?: number
  direct?: number
  rotated?: number
  attention?: number
  ffn?: number
  used?: number
  calls?: number
  fused_projections?: number
  fused?: number
  tiled?: number
  native_encode?: boolean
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
  copies?: number
  copy_bytes?: number
  staging?: boolean
  layer_requests?: number
  slot_hits?: number
  primed?: number
  profile_batches?: number
  copy_ms?: number
  wait_ms?: number
  microbatches?: number
  cached_gates?: number
  cached_qkvo?: number
  expected_replays?: number
  oversize?: number
  disabled?: number
  rejected_groups?: number
  planned_peak_bytes?: number
  hits?: number
  reused?: number
  discarded?: number
}
export type OperatorEvent = EventRow & {
  candidates?: Record<string, string>
  unused?: Record<string, string>
  operators?: Record<string, Operator>
  operator?: string
  reason?: string
  mean_ms?: Record<string, number>
  updates?: number
  partial?: boolean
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
  Object.entries(obj ?? {}).filter(([, value]) => Number.isFinite(value))
const nonnegative = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n) && n >= 0
function streamDetail(op: Operator) {
  return nonnegative(op.streamed) && op.streamed && nonnegative(op.tile_rows) && op.tile_rows
    ? '分段反向 ' + op.streamed + ' 次，每段最多 ' + op.tile_rows + ' 行'
    : ''
}

function explainFallbacks(op: Pick<Operator, 'fallbacks'>) {
  return entries(op.fallbacks).map(([reason, count]) => (reasons[reason] ?? reason) + ' ' + count)
}
function subsetDetail(label: string, part?: Subset) {
  if (!part || !nonnegative(part.used) || !nonnegative(part.calls) || !part.calls || part.used > part.calls)
    return ''
  const fallback = explainFallbacks(part)
  return (
    ' · ' +
    label +
    ' ' +
    part.used +
    ' / ' +
    part.calls +
    ' 次' +
    (fallback.length ? '（' + fallback.join('、') + '）' : '')
  )
}
function tileDetail(op: Operator) {
  const line = subsetDetail('分组遍历', op.grouped)
  if (!line || !op.grouped) return line
  const { sm, l2_bytes: bytes } = op.grouped
  return (
    line +
    (nonnegative(sm) && nonnegative(bytes)
      ? '（' + sm + ' 个 SM，L2 ' + Math.round(bytes / 2 ** 20) + ' MiB）'
      : '')
  )
}
function detail(key: string, op: Operator) {
  if (key === 'ffn_chunks' || key === 'ffn_gate') return '实际执行 ' + op.used + ' 个块'
  if (key === 'adamw_update') return '融合更新 ' + op.used + ' 步'
  if (op.calls === 0 && !['attention', 'convrot', 'weight_prefetch', 'moss_cache'].includes(key))
    return key === 'int8_decode' ? '未单独调用，矩阵融合可直接完成反量化' : '未记录到调用'
  if (key === 'moss_cache') {
    return [
      (op.microbatches ?? 0) + ' 个微批',
      '累计缓存门控 ' + (op.cached_gates ?? 0) + ' 层、Q/K/V/O ' + (op.cached_qkvo ?? 0) + ' 组',
      nonnegative(op.expected_replays) && '缓存批次预计额外投影 ' + op.expected_replays + ' 次',
      nonnegative(op.planned_peak_bytes) &&
        '计划峰值 ' + Math.ceil(op.planned_peak_bytes / 2 ** 20) + ' MiB',
      op.oversize && '超出缓存范围 ' + op.oversize + ' 批',
      op.disabled && '未启用缓存 ' + op.disabled + ' 批',
      op.rejected_groups && '合并条件变化，重算 ' + op.rejected_groups + ' 组',
    ]
      .filter(Boolean)
      .join(' · ')
  }
  if (key === 'attention') {
    const observed = entries(op.observed).map(([backend, n]) => display(backend) + ' × ' + n)
    return (
      '优先级 ' +
      display(op.preference) +
      ' · ' +
      (observed.length ? '抽样 ' + observed.join('、') : '没有抽样记录') +
      (op.aligned_queries ? ' · 查询补齐 ' + op.aligned_queries + ' 次' : '') +
      (op.fused_queries ? ' · 归一化直接补齐 ' + op.fused_queries + ' 次' : '') +
      (op.variable_calls ? ' · 变长注意力 ' + op.variable_calls + ' 次' : '') +
      (op.removed_keys ? ' · 跳过 ' + op.removed_keys + ' 个填充位置' : '') +
      (op.short_sequences ? ' · 短文本调度 ' + op.short_sequences + ' 次' : '')
    )
  }
  if (key === 'weight_prefetch') {
    if (op.prefetched_blocks != null)
      return [
        '预取 ' +
          op.prefetched_blocks +
          ' 层 · 卸载 ' +
          op.initial_blocks +
          ' → ' +
          op.selected_blocks +
          ' 层',
        op.prefetched_blocks && typeof op.staging === 'boolean' && (op.staging ? '双缓冲中转' : '锁页直传'),
        nonnegative(op.slot_hits) &&
          nonnegative(op.layer_requests) &&
          op.layer_requests > 0 &&
          op.slot_hits <= op.layer_requests &&
          '窗口命中 ' + op.slot_hits + ' / ' + op.layer_requests + ' 次',
        nonnegative(op.copies) && '全程搬运 ' + op.copies + ' 次',
        nonnegative(op.copy_bytes) && '累计 ' + (op.copy_bytes / 2 ** 30).toFixed(2) + ' GiB',
        op.primed && '其中跨批预取 ' + op.primed + ' 次',
        op.profile_batches &&
          nonnegative(op.copy_ms) &&
          nonnegative(op.wait_ms) &&
          op.profile_batches +
            ' 个微批均值，复制 ' +
            op.copy_ms.toFixed(2) +
            ' ms，计算流等待 ' +
            op.wait_ms.toFixed(2) +
            ' ms（可重叠）',
      ]
        .filter(Boolean)
        .join(' · ')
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
  const reasonsUsed = explainFallbacks(op)
  if (key === 'nvfp4_forward' || key === 'fp8_gemm' || key === 'grouped_gemm') {
    const compensated = key === 'nvfp4_forward'
    return [
      '前向 ' + ((compensated ? op.used : op.forward) ?? 0) + ' 次',
      compensated && op.chunks ? '分段计算 ' + op.chunks + ' 次' : '',
      compensated ? '输入梯度 BF16' : '输入梯度 ' + (op.backward ?? 0) + ' 次',
      streamDetail(op),
      op.direct ? '分块转置 ' + op.direct + ' 次' : '',
      op.shared ? '复用激活编码 ' + op.shared + ' 次' : '',
      reasonsUsed.length ? '回退 ' + reasonsUsed.join('、') : '',
    ]
      .filter(Boolean)
      .join(' · ')
  }
  if (key === 'convrot') {
    const inverse = entries(op.inverse).map(([name, n]) => (inverseNames[name] ?? name) + ' ' + n)
    const status = rotationStatus(op.status)
    return [
      status,
      op.calls ? '前向编码 ' + (op.used ?? 0) + ' / ' + op.calls + ' 次' : !status && '没有前向编码',
      reasonsUsed.length > 0 && '回退 ' + reasonsUsed.join('、'),
      inverse.length > 0 && '逆旋转 ' + inverse.join('、'),
    ]
      .filter(Boolean)
      .join(' · ')
  }
  if (key === 'moss_int8_split') {
    return [
      '分离 ' + (op.used ?? 0) + ' 次',
      '矩阵融合 ' + (op.fused ?? 0) + ' 次',
      op.tiled && '分步计算 ' + op.tiled + ' 次',
      op.native_encode === false && '分步编码',
    ]
      .filter(Boolean)
      .join(' · ')
  }
  if (key === 'lora_down' || key === 'moss_input' || key === 'moss_gate') {
    return [
      (key === 'lora_down' ? '投影 ' : key === 'moss_gate' ? '融合 ' : '输入 ') +
        (op.used ?? 0) +
        ' / ' +
        (op.calls ?? 0) +
        ' 次',
      op.packed && '合并 QKV ' + op.packed + ' 组',
      op.shared && '共享 INT8 ' + op.shared + ' 次',
      op.attention && '注意力 ' + op.attention + ' 次',
      op.ffn && '前馈 ' + op.ffn + ' 次',
      op.rotated && '含 ConvRot ' + op.rotated + ' 次',
      reasonsUsed.length > 0 && '回退 ' + reasonsUsed.join('、'),
    ]
      .filter(Boolean)
      .join(' · ')
  }
  const samples = Array.isArray(op.mismatch_shapes)
    ? op.mismatch_shapes
        .slice(0, 3)
        .filter((s) => [s?.rows, s?.columns, s?.rank].every((n) => Number.isSafeInteger(n) && n > 0))
        .map((s) => s.rows + '×' + s.columns + ' (Rank ' + s.rank + ')')
    : []
  return (
    (key === 'nvfp4_backward' ? '四位计算 ' : key === 'nvfp4_decode' ? '加速解码 ' : '融合 ') +
    (op.used ?? 0) +
    ' / ' +
    (op.calls ?? 0) +
    ' 次' +
    (key === 'lokr_mix' && op.fused_projections != null
      ? ' · 残差融合 ' + op.fused_projections + ' 次'
      : '') +
    (reasonsUsed.length ? ' · 回退 ' + reasonsUsed.join('、') : '') +
    (key === 'lora_backward' ? subsetDetail('逆旋转合并', op.nvfp4_inverse) : '') +
    (key === 'int8_gemm'
      ? tileDetail(op) +
        (streamDetail(op) ? ' · ' + streamDetail(op) : '') +
        subsetDetail('反向分块转置', op.direct_input) +
        subsetDetail('合并 LoRA 输入梯度', op.adapter_input)
      : '') +
    (key === 'lokr_mix' && op.factor16_used ? ' · 因子 16 命中 ' + op.factor16_used + ' 次' : '') +
    (samples.length ? ' · 校验回退示例 ' + samples.join('、') : '')
  )
}
export function operatorReport(e: OperatorEvent): Report | undefined {
  if (e.event === 'kernel_dispatch' && e.operators) {
    const lines = Object.entries(e.operators)
      .filter(([, op]) => op && typeof op === 'object')
      .map(([key, op]) => (operatorNames[key] ?? key) + '　' + detail(key, op))
    const count = lines.length
    if (e.unused && typeof e.unused === 'object')
      for (const [key, reason] of Object.entries(e.unused)) {
        if (typeof reason === 'string' && !Object.hasOwn(e.operators, key))
          lines.push((operatorNames[key] ?? key) + '　' + operatorReason(reason))
      }
    const missing = lines.length - count
    return {
      title: '算子实测 · ' + count + ' 项执行记录' + (missing ? ' · ' + missing + ' 项未启用' : ''),
      lines,
    }
  }
  if (e.event === 'kernel_plan' && e.candidates) {
    const options = Object.entries(e.candidates)
    const active = options.filter(([, state]) => state === 'candidate').length
    return {
      title: '候选算子 · ' + active + ' / ' + options.length + ' 项可尝试',
      lines: options.map(([key, state]) => (operatorNames[key] ?? key) + '　' + operatorReason(state)),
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
    return { title: (e.partial ? '训练阶段计时预览 · ' : '训练阶段计时汇总 · ') + frame, lines }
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
