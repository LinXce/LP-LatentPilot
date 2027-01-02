import { engineMessage } from '../i18n/engine.ts'
import { dateFormatter, tx, messageMap } from '../i18n/core.ts'
import { display } from '../flow/labels.ts'
import { rotationStatus } from './operatorEvents.ts'
import { speed, stages, statuses, type EventRow } from './protocol'

const clock = dateFormatter({ timeStyle: 'medium', hourCycle: 'h23' })
export function eventTime(seconds: number) {
  const date = new Date(seconds * 1000)
  return Number.isFinite(date.getTime()) ? clock.format(date) : '—'
}

const kinds: Record<string, string> = messageMap({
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
})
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
  schedule?: {
    auto_checkpoint?: boolean
    checkpoint_eager?: boolean
    checkpoint_reason?: string
    depth?: number
    pipeline_blocks?: number
  }
  pipeline_streamed_blocks?: number
  pipeline_wait_pct?: number
  pipeline_copy_gbps?: number
  pipeline_initial_images_per_sec?: number
  pipeline_candidate_images_per_sec?: number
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
  add(tx('显存分配峰值 '), e.peak_allocated_mib)
  add(tx('显存预留峰值 '), e.peak_reserved_mib)
  add(tx('进程内存峰值 '), e.peak_process_mib)
  return parts
}

export function memorySummary(e: MemoryEvent) {
  if (e.event === 'activation_policy' && e.pipeline_streamed_blocks != null && e.message) {
    const details = [tx('权重调度'), engineMessage(e.message)]
    if (e.pipeline_wait_pct != null) details.push(tx('等待占比 {0}%', e.pipeline_wait_pct.toFixed(2)))
    if (e.pipeline_copy_gbps != null) details.push(tx('传输 {0} GB/s', e.pipeline_copy_gbps.toFixed(1)))
    if (e.pipeline_initial_images_per_sec != null && e.pipeline_candidate_images_per_sec != null)
      details.push(
        tx(
          '原方案 {0} 张/s · 试用 {1} 张/s',
          e.pipeline_initial_images_per_sec.toFixed(2),
          e.pipeline_candidate_images_per_sec.toFixed(2),
        ),
      )
    return details.join(' · ')
  }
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
    return tx('{0} · {1} · 锁页内存双缓冲 2 × {2}', kinds[e.event], e.message, mib(e.tile_bytes))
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
      e.hit ? tx('底模复用命中') : tx('已为下一任务暂存底模'),
      tx('系统内存副本 {0}', size),
      ...(e.hit ? [e.retained_bytes ? tx('保留给下一任务') : tx('本次后不再保留')] : []),
    ].join(' · ')
  }
  if (e.event === 'memory_plan' && e.selected_offload_blocks != null) {
    const items = [
      e.free_device_bytes === null ? tx('内存计划') : tx('显存计划'),
      e.schedule?.pipeline_blocks != null && e.schedule.depth != null
        ? tx(
            '流水 {0} 块 · 驻留 {1} 块',
            e.selected_offload_blocks,
            e.schedule.depth - e.selected_offload_blocks,
          )
        : tx('卸载 {0} 层', e.selected_offload_blocks),
    ]
    if (e.budget_device_bytes && e.planning_device_bytes != null)
      items.push(tx('可用预算 {0} GiB', (e.planning_device_bytes / 2 ** 30).toFixed(2)))
    if (e.estimated_after_offload_bytes != null)
      items.push(tx('预计占用 {0} GiB', (e.estimated_after_offload_bytes / 2 ** 30).toFixed(2)))
    if (e.schedule?.auto_checkpoint && e.schedule.checkpoint_reason)
      items.push(tx('梯度重算（自动） · {0}', engineMessage(e.schedule.checkpoint_reason)))
    if (e.retention_bytes != null)
      items.push(
        (e.schedule?.checkpoint_eager ? tx('免重算激活预算 ') : tx('激活缓存预算 ')) +
          mib(e.retention_bytes),
      )
    return items.join(' · ')
  }
  if (e.event === 'low_vram') {
    const items = [tx('极低显存模式'), tx('按需换入 {0} 个投影', e.projections ?? 0)]
    if (e.checkpoint_host_bytes) items.push(tx('激活内存预计 {0}', mib(e.checkpoint_host_bytes)))
    if (e.gradient_host_bytes) items.push(tx('梯度内存预计 {0}', mib(e.gradient_host_bytes)))
    if (e.optimizer_host_bytes) items.push(tx('优化器内存预计 {0}', mib(e.optimizer_host_bytes)))
    if (e.conditioning_host_bytes) items.push(tx('条件层内存预计 {0}', mib(e.conditioning_host_bytes)))
    items.push(e.pinned_bytes ? tx('权重换入缓冲 {0}', mib(e.pinned_bytes)) : tx('普通内存换入'))
    return items.join(' · ')
  }
  if (e.event === 'nvfp4_backward' && e.projections)
    return tx('NVFP4 反向 · 本机校验通过 · 可用冻结投影 {0} 个', e.projections)
  if (e.event === 'acceleration' && e.prefetched_blocks != null) {
    const items = [tx('训练加速'), tx('权重预取 {0} 层', e.prefetched_blocks)]
    if (e.staging) items.push(tx('双缓冲暂存'))
    if (e.fused_kernels) items.push(tx('融合算子'))
    if (e.retained_projections) items.push(tx('跳过注意力投影重算 {0} 层', e.retained_projections))
    if (e.retained_blocks) items.push(tx('整层保留 {0} 层', e.retained_blocks))
    if (e.retained_attention_blocks) items.push(tx('注意力保留 {0} 层', e.retained_attention_blocks))
    return items.join(' · ')
  }
  if (e.event === 'moss_ffn' && e.cached_gates && e.split_down) {
    const items = [
      tx('MOSS 前馈层'),
      tx('缓存门控 {0} 层', e.cached_gates),
      tx('跳过下投影重算 {0} 层', e.split_down),
    ]
    if (e.retention_bytes != null) items.push(tx('预计激活缓存 {0}', mib(e.retention_bytes)))
    return items.join(' · ')
  }
  if (e.event === 'int8_kernels') {
    const items = [tx('INT8 算子')]
    if (e.vector_decode) items.push(tx('向量反量化'))
    if (e.vector_gradient) items.push(tx('并行梯度量化'))
    if (e.convrot_projections) {
      const impl =
        e.convrot_impl === 'mma' ? 'Tensor Core ' : e.convrot_impl === 'butterfly' ? tx('蝶形 ') : ''
      items.push(tx('ConvRot {0}可用投影 {1} 个', impl, e.convrot_projections))
    } else {
      const status = rotationStatus(e.convrot_status)
      if (status) items.push(status)
    }
    return items.join(' · ')
  }
  if (e.event === 'norm_rope' && e.head_width) return tx('Q/K 归一化与旋转融合 · 每头 {0} 维', e.head_width)
  if (e.event === 'lora_up_summary' && e.fused_calls != null && e.fallback_calls != null)
    return tx('LoRA 上投影 · 融合 {0} 次 · addmm {1} 次（含重算）', e.fused_calls, e.fallback_calls)
  if (e.event === 'lora_up_fallback' && e.rows && e.columns && e.rank)
    return tx('LoRA 上投影沿用 addmm · {0} × {1} · Rank {2}', e.rows, e.columns, e.rank)
  if (e.event === 'lora_up' && e.projections) {
    const ranks = Array.isArray(e.ranks) && e.ranks.length ? ' · Rank ' + e.ranks.join(tx('、')) : ''
    return tx('LoRA 上投影融合 · {0} 个候选投影{1}', e.projections, ranks)
  }
  if (e.event === 'fp8_decode' && e.projections) return tx('FP8 加速解码 · {0} 个投影', e.projections)
  if (e.event === 'nvfp4_forward' && e.projections)
    return tx('NVFP4 补偿前向 · {0} 个候选投影 · 输入梯度沿用 BF16', e.projections)
  if ((e.event === 'fp8_gemm' || e.event === 'grouped_gemm') && e.projections)
    return tx(
      '{0} 矩阵乘法 · {1} · {2} 个候选投影',
      e.event === 'fp8_gemm' ? 'FP8' : tx('分组 INT8'),
      e.mode === 'full' ? tx('前向与反向') : tx('仅前向'),
      e.projections,
    )
  if (e.event === 'sample_memory' && e.kv_bytes_per_condition != null)
    return tx('采样缓存 · 每个条件的 K/V 预算 {0}', mib(e.kv_bytes_per_condition))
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
  if (e.event === 'live') return e.message ? engineMessage(e.message) : tx('训练控制')
  if (e.event === 'plan' && e.plan?.data_stages?.length)
    return tx('{0} 个阶段 · 共 {1} 步', e.plan.data_stages.length, e.plan.total_steps)
  if (e.event === 'plan' && e.plan)
    return tx('训练计划已确认 · 每轮 {0} 步 · 共 {1} 步', e.plan.steps_per_epoch, e.plan.total_steps)
  if (e.event === 'model_verified' && e.file) return tx('校验模型 · {0}', e.file)
  if (e.event === 'tokens' && e.unique != null && e.longest != null)
    return tx(
      '文本编码 · {0} 条不同文本 · 最长 {1} Token{2}',
      e.unique,
      e.longest,
      e.limit ? tx(' · 上限 {0}', e.limit) : '',
    )
  if (e.event === 'text_encoder' && e.layers != null && e.offloaded != null)
    return tx('文本编码器 · 共 {0} 层 · 卸载 {1} 层', e.layers, e.offloaded)
  if (e.event === 'prepared' && e.items != null) {
    const source =
      e.slider_mode === 'text'
        ? tx('文本方向 · 无需图片')
        : e.slider_mode === 'paired'
          ? tx('{0} 对图片', e.items)
          : tx('{0} 张图片', e.items)
    return [tx('输入已就绪'), display(e.base_model), display(e.adapter), source].filter(Boolean).join(' · ')
  }
  if (e.event === 'training' && e.total_steps != null && e.total_epochs != null) {
    const mode = e.slider_mode
      ? 'Slider LoRA · ' +
        (e.slider_mode === 'paired' ? tx('配对图片') : tx('文本方向')) +
        ' · ±' +
        (e.slider_strength ?? 1) +
        ' · '
      : ''
    return tx('开始训练 · {0}{1} 轮 · 共 {2} 步', mode, e.total_epochs, e.total_steps)
  }
  if (e.step == null) return
  const step = tx('第 {0} 步 · ', e.step)
  if (e.event === 'saving' && (e.weights || e.state))
    return tx(
      '{0}正在保存{1}',
      step,
      [e.weights && tx('权重'), e.state && tx('续训检查点')].filter(Boolean).join(tx('和')),
    )
  if (e.event === 'checkpoint') return tx('{0}已保存续训检查点', step)
  if (e.event === 'export') return step + (e.ema ? tx('已导出 EMA 权重') : tx('已导出权重'))
  if (e.event === 'sampling' && e.index != null) return tx('{0}正在生成样图 {1}', step, e.index + 1)
  if (e.event === 'sample' && e.index != null && e.width && e.height)
    return tx(
      '{0}样图 {1} · {2} × {3}{4}',
      step,
      e.index + 1,
      e.width,
      e.height,
      e.seed != null ? tx(' · 种子 {0}', e.seed) : '',
    )
}
export function eventText(e: EventRow) {
  if (e.event === 'activation_policy' && 'pipeline_streamed_blocks' in e && e.message)
    return tx('权重调度') + '　' + engineMessage(e.message)
  if (e.event === 'status' && e.status) {
    const stage = e.stage && (stages[e.stage] || e.stage)
    return statuses[e.status] + (stage && stage !== statuses[e.status] ? ' · ' + stage : '')
  }
  if (e.event === 'cache')
    return tx('{0} {1} / {2} · 共享命中 {3}', stages[e.stage!], e.items, e.total, e.shared_hits)
  if (e.event === 'validating') return tx('第 {0} 步验证 {1} / {2}', e.step, e.completed, e.total)
  if (e.event === 'calibrating') return tx('通道校准 {0} / {1}', e.completed, e.total)
  if (e.event === 'model_loading') return tx('加载底模投影 {0} / {1}', e.completed, e.total)
  if (
    e.event === 'base_quantization' &&
    e.message &&
    typeof e.load_seconds === 'number' &&
    Number.isFinite(e.load_seconds) &&
    e.load_seconds > 0
  ) {
    const elapsed = e.load_seconds < 0.01 ? tx('不足 0.01 秒') : tx('{0} 秒', e.load_seconds.toFixed(2))
    return tx('底模加载　{0} · 主干加载 {1}', e.message, elapsed)
  }
  if (e.event === 'initializing') return tx('SVD 初始化 {0} / {1}', e.completed, e.total)
  if (e.event === 'sample_progress')
    return tx('第 {0} 步 · 采样 {1} / {2}', e.step, e.iteration, e.iterations)
  if (e.event === 'stage') {
    const name = stages[e.stage!] || e.stage || tx('阶段')
    if (String(e.status) === 'completed') {
      const device = e.encoding_device?.toUpperCase()
      const note = device
        ? [tx('{0} 编码', device)]
        : e.encoding_device === null
          ? [tx('全部复用缓存')]
          : []
      return [tx('{0} 完成', name), ...note, ...peaks(e)].join(' · ')
    }
    return tx('{0} 开始', name)
  }
  if (e.event === 'progress') {
    const p = e as EventRow & { loss: number; lr: number; epoch: number; it_per_sec: number }
    return tx(
      '第 {0} 轮 · 第 {1} 步 · loss {2} · lr {3} · {4}',
      p.epoch,
      p.step,
      p.loss.toPrecision(6),
      p.lr.toPrecision(4),
      speed(p.it_per_sec),
    )
  }
  if (
    e.event === 'activation_policy' &&
    e.message &&
    'retry_after_steps' in e &&
    typeof e.retry_after_steps === 'number'
  ) {
    return (
      tx('动态激活缓存') +
      '　' +
      engineMessage(e.message) +
      tx('。至少等待 {0} 步再尝试恢复此档。', e.retry_after_steps)
    )
  }
  const { event, seq, time, ...more } = e
  const summary =
    (event === 'activation_policy' || event === 'residency') && e.message
      ? engineMessage(e.message)
      : e.message
  return (kinds[event] || event) + '　' + (summary || JSON.stringify(more))
}
