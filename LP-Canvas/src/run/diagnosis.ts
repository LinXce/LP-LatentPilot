import { tx, messageMap } from '../i18n/core.ts'
import { operatorNames, stages } from './operatorEvents.ts'

const tips: Record<string, string> = messageMap({
  data: '检查编码缓存所在磁盘和内存缓存命中率，可用本机测速对比批次预读。',
  forward: '可用本机测速对比注意力后端，检查是否频繁在 CPU 和显卡间搬运权重。',
  backward: '反向通常耗时最多。显存有余量时可对比不同激活缓存设置，减少重复计算。',
  optimizer: '检查优化器的算子命中记录，以及实际参与更新的层和参数量。',
  paged_update: '分页更新包含搬运和等待。显存有余量时可对比常规更新。',
  clip: '梯度统计和裁剪可能产生同步。可检查是否开启了逐步梯度监控。',
  prepare: '更新准备包含梯度清理和初始化，请用更多步确认是否持续偏高。',
  finish: '更新收尾包含读取损失和梯度统计时的同步等待。',
  ema: 'EMA 耗时包含同步等待，可检查平均权重的存放设备。',
})
export function diagnosis(stats: Record<string, number>) {
  if (!(stats.profile_updates > 0)) return
  const rows = Object.entries(stages)
    .map(([key, label]) => ({ key, label, ms: stats['profile_' + key + '_ms'] }))
    .filter((row) => Number.isFinite(row.ms) && row.ms > 0)
    .sort((a, b) => b.ms - a.ms)
  const total = rows.reduce((ms, row) => ms + row.ms, 0)
  if (!total) return
  const main = rows[0]
  const tip =
    !stats.profile_cuda && ['forward', 'backward'].includes(main.key)
      ? tx('本次在 CPU 上计算。先核对训练设备、输入分辨率与有效批量，再对比更新速度。')
      : tips[main.key]
  return {
    main: main.label,
    percent: Math.round((main.ms * 100) / total),
    tip: stats.profile_updates < 3 ? tx('计时步数较少，可用更长的训练确认耗时分布。') : tip,
    rows: rows.map((row) => ({ ...row, percent: (row.ms * 100) / total })),
  }
}

export function cacheDiagnosis(s: Record<string, number>) {
  const count = s.cache_requests
  const hits = s.ram_cache_hits
  if (!Number.isSafeInteger(count) || count <= 0 || !Number.isSafeInteger(hits) || hits < 0 || hits > count)
    return
  const percent = Math.round((hits * 1000) / count) / 10
  const hint = s.prefetch_limited
    ? tx('部分微批超出内存缓存容量，已缩短或跳过预取。')
    : s.cache_evictions && percent < 50
      ? tx('多数读取未命中且出现过淘汰。若数据会重复使用且主存有余量，可适当提高内存缓存。')
      : ''
  return { count, hits, percent, hint }
}

const count = (n: number) => Number.isSafeInteger(n) && n >= 0

export function executionDiagnosis(stats: Record<string, number>) {
  const rows = Object.entries(operatorNames).flatMap(([key, label]) => {
    const prefix = 'op_' + key
    const calls = stats[prefix + '_calls']
    const used = stats[prefix + '_used']
    if (!count(calls) || calls === 0 || !count(used) || used > calls) return []
    const fallback = calls - used
    const mismatch = stats[prefix + '_mismatch']
    return [
      {
        key,
        label,
        calls,
        used,
        fallback,
        mismatch: count(mismatch) && mismatch <= fallback ? mismatch : 0,
      },
    ]
  })
  const backends = Object.entries({
    cudnn: 'cuDNN',
    flash: 'Flash',
    efficient: tx('高效注意力'),
    math: tx('数学实现'),
  })
    .filter(([key]) => {
      const n = stats['attention_probes_' + key]
      return count(n) && n > 0 && n <= 16
    })
    .map(([, label]) => label)
  const initial = Object.entries({
    prefetched_blocks: tx('权重预取'),
    retained_attention_blocks: tx('注意力缓存'),
    retained_blocks: tx('整层缓存'),
    cached_gates: tx('门控缓存'),
    retained_projections: tx('投影缓存'),
  }).flatMap(([key, label]) => {
    const n = stats['initial_' + key]
    if (!count(n) || !n) return []
    const via = key === 'prefetched_blocks' ? [tx('直传'), tx('中转')][stats.initial_staging] : ''
    return [tx('{0} {1} 层{2}', label, n, via ? '（' + via + '）' : '')]
  })
  if (!rows.length && !backends.length && !initial.length) return
  const fused = stats.op_lokr_projections
  const host = stats.initial_prefetch_host_mib
  const blocks = stats.initial_prefetched_blocks
  const prefetchMemory =
    count(blocks) && blocks > 0 && count(host) && host > 0
      ? host >= 1024
        ? (host / 1024).toFixed(2) + ' GiB'
        : host + ' MiB'
      : ''
  return {
    rows,
    backends,
    initial,
    prefetchMemory,
    mismatch: rows.reduce((n, r) => n + r.mismatch, 0),
    fused: count(fused) && !rows.some((row) => row.key === 'lokr_projection') ? fused : 0,
  }
}
