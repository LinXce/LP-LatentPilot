import { display } from '../flow/labels.ts'
import { rotationStatus } from './operatorEvents.ts'
import { stages, statuses, type EventRow } from './protocol'
const kinds: Record<string, string> = {
  training: '开始训练',
  prepared: '输入已就绪',
  progress: '更新',
  saving: '保存中',
  checkpoint: '保存点',
  checkpoint_retired: '自动清理',
  export: '权重',
  stopped: '收到停止响应',
  completed: '训练结束',
  sample_progress: '采样',
  sample_error: '采样失败',
  sample: '已出图',
  stage: '阶段',
  model_verified: '校验模型',
  cache: '编码',
  cache_scan: '扫描缓存',
  warning: '提示',
  error: '错误',
  tokens: '文本长度',
  memory_plan: '显存计划',
  low_vram: '极低显存模式',
  acceleration: '训练加速',
  activation_policy: '动态激活缓存',
  model_reuse: '底模复用',
  base_quantization: '底模加载',
  w4a8_decode: 'W4A8 解码',
  w6a8_decode: 'W6A8 解码',
  int8_weight: 'INT8 权重解码',
  text_graph: '文本编码重放',
  memory_staging: '权重预取',
  residency: '显存调度',
  nvfp4_backward: 'NVFP4 反向',
  fp8_decode: 'FP8 解码',
  fp8_text: 'FP8 文本解码',
  fp8_gemm: 'FP8 矩阵乘法',
  grouped_gemm: '分组 INT8 矩阵乘法',
  nvfp4_forward: 'NVFP4 补偿前向',
  int8_kernels: 'INT8 算子',
  moss_ffn: 'MOSS 前馈层',
  norm_rope: '归一化与旋转',
  lora_up: 'LoRA 上投影',
  lora_up_fallback: 'LoRA 上投影回退',
  lora_up_summary: 'LoRA 上投影统计',
  sample_memory: '采样缓存',
  model_plan: '模型计划',
  download: '下载',
}
type MemoryEvent = EventRow & {
  hit?: boolean
  size_bytes?: number
  retained_bytes?: number
  mode?: string
  peak_allocated_mib?: number
  peak_reserved_mib?: number
  peak_process_mib?: number
  free_device_bytes?: number | null
  planning_device_bytes?: number | null
  budget_device_bytes?: number
  selected_offload_blocks?: number
  schedule?: { auto_checkpoint?: boolean; checkpoint_eager?: boolean; checkpoint_reason?: string }
  estimated_after_offload_bytes?: number
  retention_bytes?: number
  pinned_bytes?: number
  tile_bytes?: number
  checkpoint_host_bytes?: number
  optimizer_host_bytes?: number
  gradient_host_bytes?: number
  conditioning_host_bytes?: number
  prefetched_blocks?: number
  retained_attention_blocks?: number
  retained_blocks?: number
  staging?: boolean
  fused_kernels?: boolean
  projections?: number
  ranks?: number[]
  fused_calls?: number
  fallback_calls?: number
  rank?: number
  rows?: number
  columns?: number
  head_width?: number
  vector_decode?: boolean
  vector_gradient?: boolean
  cached_gates?: number
  retained_projections?: number
  split_down?: number
  convrot_projections?: number
  convrot_impl?: string
  convrot_status?: string
  kv_bytes_per_condition?: number
}

function peaks(e: MemoryEvent) {
  const parts: string[] = []
  const add = (label: string, n?: number) => {
    if (n != null && Number.isFinite(n) && n > 0)
      parts.push(label + (n < 1024 ? n.toFixed(1) + ' MiB' : (n / 1024).toFixed(2) + ' GiB'))
  }
  add('显存分配峰值 ', e.peak_allocated_mib)
  add('显存预留峰值 ', e.peak_reserved_mib)
  add('进程内存峰值 ', e.peak_process_mib)
  return parts
}

export function memorySummary(e: MemoryEvent) {
  if (e.event === 'completed' || e.event === 'stopped') {
    const values = peaks(e)
    if (values.length) return [kinds[e.event], ...values].join(' · ')
  }
  const mib = (n: number) => (n / 2 ** 20).toFixed(1) + ' MiB'
  if (
    (e.event === 'w4a8_decode' || e.event === 'w6a8_decode') &&
    e.message &&
    e.tile_bytes &&
    e.tile_bytes > 0 &&
    e.pinned_bytes === 2 * e.tile_bytes
  )
    return kinds[e.event] + ' · ' + e.message + ' · 锁页内存双缓冲 2 × ' + mib(e.tile_bytes)
  if (
    e.event === 'model_reuse' &&
    typeof e.hit === 'boolean' &&
    e.size_bytes &&
    e.size_bytes > 0 &&
    Number.isSafeInteger(e.size_bytes) &&
    (e.retained_bytes === e.size_bytes || (e.hit && e.retained_bytes === 0))
  ) {
    const size = e.size_bytes >= 2 ** 30 ? (e.size_bytes / 2 ** 30).toFixed(2) + ' GiB' : mib(e.size_bytes)
    return [
      e.hit ? '底模复用命中' : '已为下一任务暂存底模',
      '系统内存副本 ' + size,
      ...(e.hit ? [e.retained_bytes ? '保留给下一任务' : '本次后不再保留'] : []),
    ].join(' · ')
  }
  if (e.event === 'memory_plan' && e.selected_offload_blocks != null) {
    const items = [
      e.free_device_bytes === null ? '内存计划' : '显存计划',
      '卸载 ' + e.selected_offload_blocks + ' 层',
    ]
    if (e.budget_device_bytes && e.planning_device_bytes != null)
      items.push('可用预算 ' + (e.planning_device_bytes / 2 ** 30).toFixed(2) + ' GiB')
    if (e.estimated_after_offload_bytes != null)
      items.push('预计占用 ' + (e.estimated_after_offload_bytes / 2 ** 30).toFixed(2) + ' GiB')
    if (e.schedule?.auto_checkpoint && e.schedule.checkpoint_reason)
      items.push('梯度重算（自动） · ' + e.schedule.checkpoint_reason)
    if (e.retention_bytes != null)
      items.push(
        (e.schedule?.checkpoint_eager ? '免重算激活预算 ' : '激活缓存预算 ') + mib(e.retention_bytes),
      )
    return items.join(' · ')
  }
  if (e.event === 'low_vram') {
    const items = ['极低显存模式', '按需换入 ' + (e.projections ?? 0) + ' 个投影']
    if (e.checkpoint_host_bytes) items.push('激活内存预计 ' + mib(e.checkpoint_host_bytes))
    if (e.gradient_host_bytes) items.push('梯度内存预计 ' + mib(e.gradient_host_bytes))
    if (e.optimizer_host_bytes) items.push('优化器内存预计 ' + mib(e.optimizer_host_bytes))
    if (e.conditioning_host_bytes) items.push('条件层内存预计 ' + mib(e.conditioning_host_bytes))
    items.push(e.pinned_bytes ? '权重换入缓冲 ' + mib(e.pinned_bytes) : '普通内存换入')
    return items.join(' · ')
  }
  if (e.event === 'nvfp4_backward' && e.projections)
    return 'NVFP4 反向 · 本机校验通过 · 可用冻结投影 ' + e.projections + ' 个'
  if (e.event === 'acceleration' && e.prefetched_blocks != null) {
    const items = ['训练加速', '权重预取 ' + e.prefetched_blocks + ' 层']
    if (e.staging) items.push('双缓冲暂存')
    if (e.fused_kernels) items.push('融合算子')
    if (e.retained_projections) items.push('跳过注意力投影重算 ' + e.retained_projections + ' 层')
    if (e.retained_blocks) items.push('整层保留 ' + e.retained_blocks + ' 层')
    if (e.retained_attention_blocks) items.push('注意力保留 ' + e.retained_attention_blocks + ' 层')
    return items.join(' · ')
  }
  if (e.event === 'moss_ffn' && e.cached_gates && e.split_down) {
    const items = [
      'MOSS 前馈层',
      '缓存门控 ' + e.cached_gates + ' 层',
      '跳过下投影重算 ' + e.split_down + ' 层',
    ]
    if (e.retention_bytes != null) items.push('预计激活缓存 ' + mib(e.retention_bytes))
    return items.join(' · ')
  }
  if (e.event === 'int8_kernels') {
    const items = ['INT8 算子']
    if (e.vector_decode) items.push('向量反量化')
    if (e.vector_gradient) items.push('并行梯度量化')
    if (e.convrot_projections) {
      const impl = e.convrot_impl === 'mma' ? 'Tensor Core ' : e.convrot_impl === 'butterfly' ? '蝶形 ' : ''
      items.push('ConvRot ' + impl + '可用投影 ' + e.convrot_projections + ' 个')
    } else {
      const status = rotationStatus(e.convrot_status)
      if (status) items.push(status)
    }
    return items.join(' · ')
  }
  if (e.event === 'norm_rope' && e.head_width) return 'Q/K 归一化与旋转融合 · 每头 ' + e.head_width + ' 维'
  if (e.event === 'lora_up_summary' && e.fused_calls != null && e.fallback_calls != null)
    return 'LoRA 上投影 · 融合 ' + e.fused_calls + ' 次 · addmm ' + e.fallback_calls + ' 次（含重算）'
  if (e.event === 'lora_up_fallback' && e.rows && e.columns && e.rank)
    return 'LoRA 上投影沿用 addmm · ' + e.rows + ' × ' + e.columns + ' · Rank ' + e.rank
  if (e.event === 'lora_up' && e.projections) {
    const ranks = Array.isArray(e.ranks) && e.ranks.length ? ' · Rank ' + e.ranks.join('、') : ''
    return 'LoRA 上投影融合 · ' + e.projections + ' 个候选投影' + ranks
  }
  if (e.event === 'fp8_decode' && e.projections) return 'FP8 加速解码 · ' + e.projections + ' 个投影'
  if (e.event === 'nvfp4_forward' && e.projections)
    return 'NVFP4 补偿前向 · ' + e.projections + ' 个候选投影 · 输入梯度沿用 BF16'
  if ((e.event === 'fp8_gemm' || e.event === 'grouped_gemm') && e.projections)
    return (
      (e.event === 'fp8_gemm' ? 'FP8' : '分组 INT8') +
      ' 矩阵乘法 · ' +
      (e.mode === 'full' ? '前向与反向' : '仅前向') +
      ' · ' +
      e.projections +
      ' 个候选投影'
    )
  if (e.event === 'sample_memory' && e.kv_bytes_per_condition != null)
    return '采样缓存 · 每个条件的 K/V 预算 ' + mib(e.kv_bytes_per_condition)
}
type JobEvent = EventRow & {
  slider_mode?: 'paired' | 'text'
  slider_strength?: number
  base_model?: string
  adapter?: string
  unique?: number
  longest?: number
  limit?: number
  layers?: number
  offloaded?: number
  total_steps?: number
  total_epochs?: number
  weights?: boolean
  state?: boolean
  ema?: boolean
  width?: number
  height?: number
  seed?: number
}

// Keep the full event under its disclosure, including paths and per-layer estimates.
export function jobSummary(e: JobEvent) {
  if (e.event === 'live') return e.message || '训练控制'
  if (e.event === 'plan' && e.plan)
    return `训练计划已确认 · 每轮 ${e.plan.steps_per_epoch} 步 · 共 ${e.plan.total_steps} 步`
  if (e.event === 'model_verified' && e.file) return '校验模型 · ' + e.file
  if (e.event === 'tokens' && e.unique != null && e.longest != null)
    return (
      '文本编码 · ' +
      e.unique +
      ' 条不同文本 · 最长 ' +
      e.longest +
      ' Token' +
      (e.limit ? ' · 上限 ' + e.limit : '')
    )
  if (e.event === 'text_encoder' && e.layers != null && e.offloaded != null)
    return '文本编码器 · 共 ' + e.layers + ' 层 · 卸载 ' + e.offloaded + ' 层'
  if (e.event === 'prepared' && e.items != null) {
    const source =
      e.slider_mode === 'text'
        ? '文本方向 · 无需图片'
        : e.slider_mode === 'paired'
          ? e.items + ' 对图片'
          : e.items + ' 张图片'
    return ['输入已就绪', display(e.base_model), display(e.adapter), source].filter(Boolean).join(' · ')
  }
  if (e.event === 'training' && e.total_steps != null && e.total_epochs != null) {
    const mode = e.slider_mode
      ? 'Slider LoRA · ' +
        (e.slider_mode === 'paired' ? '配对图片' : '文本方向') +
        ' · ±' +
        (e.slider_strength ?? 1) +
        ' · '
      : ''
    return '开始训练 · ' + mode + e.total_epochs + ' 轮 · 共 ' + e.total_steps + ' 步'
  }
  if (e.step == null) return
  const step = '第 ' + e.step + ' 步 · '
  if (e.event === 'saving' && (e.weights || e.state))
    return step + '正在保存' + [e.weights && '权重', e.state && '续训检查点'].filter(Boolean).join('和')
  if (e.event === 'checkpoint') return step + '已保存续训检查点'
  if (e.event === 'export') return step + (e.ema ? '已导出 EMA 权重' : '已导出权重')
  if (e.event === 'sampling' && e.index != null) return step + '正在生成样图 ' + (e.index + 1)
  if (e.event === 'sample' && e.index != null && e.width && e.height)
    return (
      step +
      '样图 ' +
      (e.index + 1) +
      ' · ' +
      e.width +
      ' × ' +
      e.height +
      (e.seed != null ? ' · 种子 ' + e.seed : '')
    )
}
export function eventText(e: EventRow) {
  if (e.event === 'status' && e.status) {
    const stage = e.stage && (stages[e.stage] || e.stage)
    return statuses[e.status] + (stage && stage !== statuses[e.status] ? ' · ' + stage : '')
  }
  if (e.event === 'cache')
    return stages[e.stage!] + ' ' + e.items + ' / ' + e.total + ' · 共享命中 ' + e.shared_hits
  if (e.event === 'validating') return '第 ' + e.step + ' 步验证 ' + e.completed + ' / ' + e.total
  if (e.event === 'calibrating') return '通道校准 ' + e.completed + ' / ' + e.total
  if (e.event === 'model_loading') return '加载底模投影 ' + e.completed + ' / ' + e.total
  if (
    e.event === 'base_quantization' &&
    e.message &&
    typeof e.load_seconds === 'number' &&
    Number.isFinite(e.load_seconds) &&
    e.load_seconds > 0
  ) {
    const elapsed = e.load_seconds < 0.01 ? '不足 0.01 秒' : e.load_seconds.toFixed(2) + ' 秒'
    return '底模加载　' + e.message + ' · 主干加载 ' + elapsed
  }
  if (e.event === 'initializing') return 'SVD 初始化 ' + e.completed + ' / ' + e.total
  if (e.event === 'sample_progress')
    return '第 ' + e.step + ' 步 · 采样 ' + e.iteration + ' / ' + e.iterations
  if (e.event === 'stage') {
    const name = stages[e.stage!] || e.stage || '阶段'
    if (String(e.status) === 'completed') {
      const device = e.encoding_device?.toUpperCase()
      const note = device ? [device + ' 编码'] : e.encoding_device === null ? ['全部复用缓存'] : []
      return [name + ' 完成', ...note, ...peaks(e)].join(' · ')
    }
    return name + ' 开始'
  }
  if (e.event === 'progress') {
    const p = e as EventRow & { loss: number; lr: number; epoch: number; it_per_sec: number }
    return (
      '第 ' +
      p.epoch +
      ' 轮 · 第 ' +
      p.step +
      ' 步 · loss ' +
      p.loss.toPrecision(6) +
      ' · lr ' +
      p.lr.toPrecision(4) +
      ' · ' +
      p.it_per_sec +
      ' it/s'
    )
  }
  const { event, seq, time, ...more } = e
  return (kinds[event] || event) + '　' + (e.message || JSON.stringify(more))
}
