import { stages, statuses, type EventRow } from './protocol'
const kinds: Record<string, string> = {
  training: '开始训练',
  prepared: '输入已就绪',
  progress: '更新',
  saving: '保存中',
  checkpoint: '保存点',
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
  acceleration: '训练加速',
  fp8_decode: 'FP8 解码',
  int8_kernels: 'INT8 算子',
  norm_rope: '归一化与旋转',
  lora_up: 'LoRA 上投影',
  lora_up_fallback: 'LoRA 上投影回退',
  lora_up_summary: 'LoRA 上投影统计',
  sample_memory: '采样缓存',
  model_plan: '模型计划',
  download: '下载',
}
type MemoryEvent = EventRow & {
  free_device_bytes?: number | null
  selected_offload_blocks?: number
  estimated_after_offload_bytes?: number
  retention_bytes?: number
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
  convrot_projections?: number
  convrot_impl?: string
  kv_bytes_per_condition?: number
}

export function memorySummary(e: MemoryEvent) {
  const mib = (n: number) => (n / 2 ** 20).toFixed(1) + ' MiB'
  if (e.event === 'memory_plan' && e.selected_offload_blocks != null) {
    const items = [
      e.free_device_bytes === null ? '内存计划' : '显存计划',
      '卸载 ' + e.selected_offload_blocks + ' 层',
    ]
    if (e.estimated_after_offload_bytes != null)
      items.push('预计占用 ' + (e.estimated_after_offload_bytes / 2 ** 30).toFixed(2) + ' GiB')
    if (e.retention_bytes != null) items.push('额外激活缓存 ' + mib(e.retention_bytes))
    return items.join(' · ')
  }
  if (e.event === 'acceleration' && e.prefetched_blocks != null) {
    const items = ['训练加速', '权重预取 ' + e.prefetched_blocks + ' 层']
    if (e.staging) items.push('双缓冲暂存')
    if (e.fused_kernels) items.push('融合算子')
    if (e.retained_blocks) items.push('整层保留 ' + e.retained_blocks + ' 层')
    if (e.retained_attention_blocks) items.push('注意力保留 ' + e.retained_attention_blocks + ' 层')
    return items.join(' · ')
  }
  if (e.event === 'int8_kernels') {
    const items = ['INT8 算子']
    if (e.vector_decode) items.push('向量反量化')
    if (e.convrot_projections) {
      const impl = e.convrot_impl === 'mma' ? 'Tensor Core ' : e.convrot_impl === 'butterfly' ? '蝶形 ' : ''
      items.push('ConvRot ' + impl + '融合 ' + e.convrot_projections + ' 个投影')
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
  if (e.event === 'sample_memory' && e.kv_bytes_per_condition != null)
    return '采样缓存 · 每个条件的 K/V 预算 ' + mib(e.kv_bytes_per_condition)
}
export function eventText(e: EventRow) {
  if (e.event === 'status' && e.status) return statuses[e.status] + (e.stage ? ' · ' + stages[e.stage] : '')
  if (e.event === 'cache')
    return stages[e.stage!] + ' ' + e.items + ' / ' + e.total + ' · 共享命中 ' + e.shared_hits
  if (e.event === 'validating') return '第 ' + e.step + ' 步验证 ' + e.completed + ' / ' + e.total
  if (e.event === 'calibrating') return '通道校准 ' + e.completed + ' / ' + e.total
  if (e.event === 'initializing') return 'SVD 初始化 ' + e.completed + ' / ' + e.total
  if (e.event === 'sample_progress')
    return '第 ' + e.step + ' 步 · 采样 ' + e.iteration + ' / ' + e.iterations
  if (e.event === 'stage') return stages[e.stage!] + (String(e.status) === 'completed' ? ' 完成' : ' 开始')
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
