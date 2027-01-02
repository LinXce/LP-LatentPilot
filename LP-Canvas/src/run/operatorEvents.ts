import { tx, messageMap } from '../i18n/core.ts'
import type { EventRow } from './protocol.ts'
import { display } from '../flow/labels.ts'

export const operatorNames: Record<string, string> = messageMap({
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
  moss_frozen_ffn: '冻结前馈融合',
  moss_gate_gradient: '门控梯度编码',
  moss_residual_fusion: '残差读写融合',
  moss_cache_policy: '投影缓存分配',
  moss_tile_order: '变长矩阵分块',
  moss_lokr_backward: 'LoKr 因子反向',
  moss_single_attention: '单图注意力反向',
  moss_projection_counts: 'MOSS 投影核对',
  moss_flash_varlen: 'Flash 变长注意力',
  async_activation_offload: '异步激活卸载',
  nvfp4_backward: 'NVFP4 冻结层反向',
  nvfp4_decode: 'NVFP4 底模解码',
  nf4_decode: 'NF4 底模解码',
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
})
const reasons: Record<string, string> = messageMap({
  mismatch: '数值校验未通过',
  single_batch: '只有单图微批',
  dense_suffix: '需要连续训练末尾各层的全部投影',
  no_prefix: '没有完整冻结的前缀层',
  provider: '注意力后端不支持此布局',
  gradient_changed: '梯度已改变，重新编码',
  deterministic: '确定性计算',
  low_vram: '极低显存模式',
  residual: '使用了其他残差计算方式',
  on_demand: '按需取回',
  activation_offload: '未开启激活卸载',
  attention_backend: '指定了其他注意力后端',
  precision: '训练精度不匹配',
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
  no_nf4: '没有可转换为 NF4 的浮点投影',
  no_fp8: '没有可解码的 FP8 投影',
  no_grouped: '没有 W4A8 或 W6A8 投影',
  gemm: '矩阵乘法在本机不可用',
  no_nvfp4: '没有可解码的 NVFP4 投影',
  decoder_unavailable: '快速解码不可用，按分块读取权重',
  packed_prefetch: '混合精度或极低显存下，NVFP4 按投影传输',
  no_rotation: '未启用 ConvRot 编码',
  not_observed: '未记录到调用',
})
export const operatorReason = (state: string) =>
  state === 'candidate' ? tx('待运行时判断') : Object.hasOwn(reasons, state) ? reasons[state] : state
const inverseNames: Record<string, string> = messageMap({
  nvfp4: 'NVFP4',
  int8_gemm: 'INT8 矩阵融合',
  decode: '反量化',
  native: '原计算',
})
export function rotationStatus(status?: string) {
  if (status === 'unrotated') return reasons.unrotated
  if (status && status !== 'ready' && Object.hasOwn(reasons, status))
    return tx('ConvRot 沿用原计算（{0}）', reasons[status])
}
export const stages: Record<string, string> = messageMap({
  prepare: '更新准备',
  data: '数据与传输',
  forward: '前向',
  backward: '反向',
  clip: '梯度裁剪',
  optimizer: '优化器',
  paged_update: '分页更新',
  ema: 'EMA',
  finish: '更新收尾',
})
interface Subset {
  used: number
  calls: number
  fallbacks?: Record<string, number>
}
interface Operator {
  backend?: string
  removed_rows?: number
  offloaded?: number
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
  window_slots?: number
  streaming_blocks?: number
  retained_blocks?: number
  retained_copy_bytes?: number
  copy_ms?: number
  wait_ms?: number
  microbatches?: number
  cached_gates?: number
  cached_qkvo?: number
  cached_qkv?: number
  cached_output?: number
  encoded?: number
  projected?: number
  replays?: number
  replayed?: number
  matched?: boolean
  groups?: Record<string, number>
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
    ? tx('分段反向 {0} 次，每段最多 {1} 行', op.streamed, op.tile_rows)
    : ''
}

function explainFallbacks(op: Pick<Operator, 'fallbacks'>) {
  return entries(op.fallbacks).map(([reason, count]) => (reasons[reason] ?? reason) + ' ' + count)
}
function subsetDetail(label: string, part?: Subset) {
  if (!part || !nonnegative(part.used) || !nonnegative(part.calls) || !part.calls || part.used > part.calls)
    return ''
  const fallback = explainFallbacks(part)
  return tx(
    ' · {0} {1} / {2} 次{3}',
    label,
    part.used,
    part.calls,
    fallback.length ? '（' + fallback.join(tx('、')) + '）' : '',
  )
}
function tileDetail(op: Operator) {
  const line = subsetDetail(tx('分组遍历'), op.grouped)
  if (!line || !op.grouped) return line
  const { sm, l2_bytes: bytes } = op.grouped
  return (
    line +
    (nonnegative(sm) && nonnegative(bytes)
      ? tx('（{0} 个 SM，L2 {1} MiB）', sm, Math.round(bytes / 2 ** 20))
      : '')
  )
}
function detail(key: string, op: Operator) {
  if (key === 'ffn_chunks' || key === 'ffn_gate') return tx('实际执行 {0} 个块', op.used)
  if (key === 'adamw_update') return tx('融合更新 {0} 步', op.used)
  if (op.calls === 0 && !['attention', 'convrot', 'weight_prefetch', 'moss_cache'].includes(key))
    return key === 'int8_decode' ? tx('未单独调用，矩阵融合可直接完成反量化') : tx('未记录到调用')
  if (key === 'moss_projection_counts') {
    return [
      tx('前向 {0} 次 · 反向 {1} 次', op.forward ?? 0, op.backward ?? 0),
      nonnegative(op.replays) && tx('其中重算 {0} 次', op.replays),
      op.matched === undefined ? '' : op.matched ? tx('与计划一致') : tx('与计划有差异，跳过推荐'),
    ]
      .filter(Boolean)
      .join(' · ')
  }
  if (key === 'moss_tile_order')
    return tx(
      '调整遍历顺序 {0} / {1} 次 · {2} 种分组',
      op.used ?? 0,
      op.calls ?? 0,
      Object.keys(op.groups ?? {}).length,
    )
  if (key === 'moss_gate_gradient') return tx('复用梯度编码 {0} / {1} 次', op.used ?? 0, op.encoded ?? 0)
  if (key === 'moss_residual_fusion')
    return tx(
      '写回 {0} 次 · 复用梯度编码 {1} / {2} 次',
      op.projected ?? 0,
      Math.max(0, (op.used ?? 0) - (op.projected ?? 0)),
      op.encoded ?? 0,
    )
  if (key === 'moss_cache' || key === 'moss_cache_policy') {
    return [
      tx('{0} 个微批', op.microbatches ?? 0),
      key === 'moss_cache_policy'
        ? tx(
            '累计缓存门控 {0} 层、QKV {1} 层、O {2} 层',
            op.cached_gates ?? 0,
            op.cached_qkv ?? 0,
            op.cached_output ?? 0,
          )
        : tx('累计缓存门控 {0} 层、Q/K/V/O {1} 组', op.cached_gates ?? 0, op.cached_qkvo ?? 0),
      nonnegative(op.expected_replays) && tx('缓存批次预计额外投影 {0} 次', op.expected_replays),
      nonnegative(op.planned_peak_bytes) &&
        tx('计划峰值 {0} MiB', Math.ceil(op.planned_peak_bytes / 2 ** 20)),
      op.oversize && tx('超出缓存范围 {0} 批', op.oversize),
      op.disabled && tx('未启用缓存 {0} 批', op.disabled),
      op.rejected_groups && tx('合并条件变化，重算 {0} 组', op.rejected_groups),
    ]
      .filter(Boolean)
      .join(' · ')
  }
  if (key === 'attention') {
    const observed = entries(op.observed).map(([backend, n]) => display(backend) + ' × ' + n)
    return tx(
      '优先级 {0} · {1}{2}{3}{4}{5}{6}',
      display(op.preference),
      observed.length ? tx('抽样 {0}', observed.join(tx('、'))) : tx('没有抽样记录'),
      op.aligned_queries ? tx(' · 查询补齐 {0} 次', op.aligned_queries) : '',
      op.fused_queries ? tx(' · 归一化直接补齐 {0} 次', op.fused_queries) : '',
      op.variable_calls ? tx(' · 变长注意力 {0} 次', op.variable_calls) : '',
      op.removed_keys ? tx(' · 跳过 {0} 个填充位置', op.removed_keys) : '',
      op.short_sequences ? tx(' · 短文本调度 {0} 次', op.short_sequences) : '',
    )
  }
  if (key === 'weight_prefetch') {
    if (op.prefetched_blocks != null)
      return [
        tx('预取 {0} 层 · 卸载 {1} → {2} 层', op.prefetched_blocks, op.initial_blocks, op.selected_blocks),
        op.prefetched_blocks &&
          typeof op.staging === 'boolean' &&
          (op.staging ? tx('双缓冲中转') : tx('锁页直传')),
        op.window_slots &&
          nonnegative(op.streaming_blocks) &&
          tx(
            '结束时 {0} 槽 · 流水 {1} 块 · 额外驻留 {2} 块',
            op.window_slots,
            op.streaming_blocks,
            op.retained_blocks ?? 0,
          ),
        nonnegative(op.slot_hits) &&
          nonnegative(op.layer_requests) &&
          op.layer_requests > 0 &&
          op.slot_hits <= op.layer_requests &&
          tx('窗口命中 {0} / {1} 次', op.slot_hits, op.layer_requests),
        nonnegative(op.copies) && tx('全程搬运 {0} 次', op.copies),
        nonnegative(op.copy_bytes) && tx('累计 {0} GiB', (op.copy_bytes / 2 ** 30).toFixed(2)),
        op.primed && tx('其中跨批预取 {0} 次', op.primed),
        op.profile_batches &&
          nonnegative(op.copy_ms) &&
          nonnegative(op.wait_ms) &&
          tx(
            '{0} 个微批均值，复制 {1} ms，计算流等待 {2} ms（可重叠）',
            op.profile_batches,
            op.copy_ms.toFixed(2),
            op.wait_ms.toFixed(2),
          ),
      ]
        .filter(Boolean)
        .join(' · ')
    return tx(
      '投影命中 {0} 次 · 复用 {1} 次 · 丢弃 {2} 次',
      op.hits ?? 0,
      op.reused ?? 0,
      op.discarded ?? 0,
    )
  }
  const reasonsUsed = explainFallbacks(op)
  if (key === 'nvfp4_forward' || key === 'fp8_gemm' || key === 'grouped_gemm') {
    const compensated = key === 'nvfp4_forward'
    return [
      tx('前向 {0} 次', (compensated ? op.used : op.forward) ?? 0),
      compensated && op.chunks ? tx('分段计算 {0} 次', op.chunks) : '',
      compensated ? tx('输入梯度 BF16') : tx('输入梯度 {0} 次', op.backward ?? 0),
      streamDetail(op),
      op.direct ? tx('分块转置 {0} 次', op.direct) : '',
      op.shared ? tx('复用激活编码 {0} 次', op.shared) : '',
      reasonsUsed.length ? tx('回退 {0}', reasonsUsed.join(tx('、'))) : '',
    ]
      .filter(Boolean)
      .join(' · ')
  }
  if (key === 'convrot') {
    const inverse = entries(op.inverse).map(([name, n]) => (inverseNames[name] ?? name) + ' ' + n)
    const status = rotationStatus(op.status)
    return [
      status,
      op.calls ? tx('前向编码 {0} / {1} 次', op.used ?? 0, op.calls) : !status && tx('没有前向编码'),
      reasonsUsed.length > 0 && tx('回退 {0}', reasonsUsed.join(tx('、'))),
      inverse.length > 0 && tx('逆旋转 {0}', inverse.join(tx('、'))),
    ]
      .filter(Boolean)
      .join(' · ')
  }
  if (key === 'moss_flash_varlen') {
    if (op.backend === 'mismatch') return tx('数值校验未通过')
    if (op.backend === 'unavailable') return tx('没有可用的 Flash 变长内核，已沿用常规注意力')
    if (!op.used) return tx('本次没有符合条件的不等长批次')
    return (
      tx(
        '{0} · 调用 {1} 次 · 累计去除 {2} 个填充位置',
        op.backend ?? 'Flash',
        op.used,
        op.removed_rows ?? 0,
      ) + (op.replayed ? tx(' · 复用 {0} 次', op.replayed) : '')
    )
  }
  if (key === 'async_activation_offload')
    return tx('卸载 {0} 次 · 提前取回 {1} / {2} 次', op.offloaded ?? 0, op.used ?? 0, op.calls ?? 0)
  if (key === 'moss_int8_split') {
    return [
      tx('分离 {0} 次', op.used ?? 0),
      tx('矩阵融合 {0} 次', op.fused ?? 0),
      op.tiled && tx('分步计算 {0} 次', op.tiled),
      op.native_encode === false && tx('分步编码'),
    ]
      .filter(Boolean)
      .join(' · ')
  }
  if (key === 'lora_down' || key === 'moss_input' || key === 'moss_gate') {
    return [
      tx(
        '{0} / {1} 次',
        (key === 'lora_down' ? tx('投影 ') : key === 'moss_gate' ? tx('融合 ') : tx('输入 ')) +
          (op.used ?? 0),
        op.calls ?? 0,
      ),
      op.packed && tx('合并 QKV {0} 组', op.packed),
      op.shared && tx('共享 INT8 {0} 次', op.shared),
      op.attention && tx('注意力 {0} 次', op.attention),
      op.ffn && tx('前馈 {0} 次', op.ffn),
      op.rotated && tx('含 ConvRot {0} 次', op.rotated),
      reasonsUsed.length > 0 && tx('回退 {0}', reasonsUsed.join(tx('、'))),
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
  return tx(
    '{0} / {1} 次{2}{3}{4}{5}{6}{7}',
    (key === 'nvfp4_backward' ? tx('四位计算 ') : key === 'nvfp4_decode' ? tx('加速解码 ') : tx('融合 ')) +
      (op.used ?? 0),
    op.calls ?? 0,
    key === 'lokr_mix' && op.fused_projections != null
      ? tx(' · 残差融合 {0} 次', op.fused_projections)
      : '',
    reasonsUsed.length ? tx(' · 回退 {0}', reasonsUsed.join(tx('、'))) : '',
    key === 'lora_backward' ? subsetDetail(tx('逆旋转合并'), op.nvfp4_inverse) : '',
    key === 'int8_gemm'
      ? tileDetail(op) +
          (streamDetail(op) ? ' · ' + streamDetail(op) : '') +
          subsetDetail(tx('反向分块转置'), op.direct_input) +
          subsetDetail(tx('合并 LoRA 输入梯度'), op.adapter_input)
      : '',
    key === 'lokr_mix' && op.factor16_used ? tx(' · 因子 16 命中 {0} 次', op.factor16_used) : '',
    samples.length ? tx(' · 校验回退示例 {0}', samples.join(tx('、'))) : '',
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
      title: tx('算子实测 · {0} 项执行记录{1}', count, missing ? tx(' · {0} 项未启用', missing) : ''),
      lines,
    }
  }
  if (e.event === 'kernel_plan' && e.candidates) {
    const options = Object.entries(e.candidates)
    const active = options.filter(([, state]) => state === 'candidate').length
    return {
      title: tx('候选算子 · {0} / {1} 项可尝试', active, options.length),
      lines: options.map(([key, state]) => (operatorNames[key] ?? key) + '　' + operatorReason(state)),
    }
  }
  if (e.event === 'kernel_profile') {
    const stats = e.truncated ? [] : entries(e.mean_ms)
    const lines = stats.map(([name, ms]) => (stages[name] ?? name) + '　' + ms.toFixed(2) + ' ms')
    if (e.overlapped_ema_steps)
      lines.push(
        tx('全程有 {0} 次 CPU EMA 与前向重叠，EMA 耗时只反映主计算流上的等待。', e.overlapped_ema_steps),
      )
    const frame = e.truncated
      ? tx('采集达到上限，省略均值')
      : !stats.length
        ? tx('预热后无完整更新')
        : tx('{0} · {1} 次更新均值', e.clock === 'cuda' ? 'CUDA' : 'CPU', e.updates)
    return { title: (e.partial ? tx('训练阶段计时预览 · ') : tx('训练阶段计时汇总 · ')) + frame, lines }
  }
  if (e.event === 'kernel_fallback' && e.operator && e.reason)
    return {
      title: tx(
        '{0} · 沿用原有实现 · {1}',
        operatorNames[e.operator] ?? e.operator,
        reasons[e.reason] ?? e.reason,
      ),
      lines: [],
    }
  if (e.event === 'ffn_chunks' && e.rows)
    return { title: tx('前馈分块 · 每块目标上限 {0} 行', e.rows), lines: [] }
  if (e.event === 'ffn_summary' && e.rows && e.blocks != null)
    return { title: tx('前馈分块 · 实际分块 {0} 次 · 每块目标上限 {1} 行', e.blocks, e.rows), lines: [] }
  if (e.event === 'projection_prefetch' && e.projections && e.max_bytes)
    return {
      title: tx(
        '投影预取 · {0} 个投影 · 工作区 {1} MiB',
        e.projections,
        (e.max_bytes / 2 ** 20).toFixed(1),
      ),
      lines: [],
    }
}
