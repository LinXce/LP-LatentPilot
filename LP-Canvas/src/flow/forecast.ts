import { tx } from '../i18n/core.ts'
export interface Forecast {
  previous?: import('./trainingReport').PreviousSettings
  counts: { remaining: number; weights: number; states: number; images: number; validation: number }
  space: {
    state_slots?: number
    timed?: boolean
    keep?: number
    state_bytes?: number
    reserve_gib?: number
    weights_bytes: number
    states_bytes: number
    images_bytes: number
    total_bytes: number
    free_bytes?: number
    cache_bytes?: number
    shared_cache_max_bytes?: number
    text_estimated?: boolean
    text_unknown?: boolean
  }
  timing: {
    setup: number | null
    save: number | null
    sample: number | null
    validation: number | null
    ram_mib: number | null
    reserved_mib: number | null
    phase_reserved_mib?: Record<string, number>
    phase_source?: 'history' | 'similar'
  }
  timestamp: number
  rate?: number
  rate_min?: number
  rate_max?: number
  observations?: number
  source?: 'history' | 'probe' | 'similar'
}

// Only quote overhead that has a measurement. The UI identifies missing stages separately.
export function predict(v: Forecast, speed?: number) {
  const t = v.timing,
    c = v.counts
  const manual = speed != null && typeof speed === 'number'
  const rate = manual ? speed : v.rate
  const segments = [
    { label: tx('准备与核验'), seconds: t.setup, needed: true },
    { label: tx('保存'), seconds: t.save, needed: !!(c.weights + c.states) },
    { label: tx('采样'), seconds: t.sample, needed: c.images > 0 },
    { label: tx('验证'), seconds: t.validation, needed: c.validation > 0 },
  ].filter((s) => s.needed)
  const additional = segments.reduce((sum, t) => sum + (t.seconds ?? 0), 0)
  const missing = segments.filter((s) => s.seconds == null).map((s) => s.label)
  const total = (hz: number | undefined) =>
    hz && Number.isFinite(hz) && hz > 0 ? c.remaining / hz + additional : undefined
  const seconds = total(rate)
  const fastest = manual ? undefined : total(v.rate_max),
    slowest = manual ? undefined : total(v.rate_min)
  const provenance = manual
    ? tx('手填速度')
    : v.source === 'probe'
      ? tx('本机测速')
      : v.source === 'history'
        ? tx('同配置记录 {0} 次', v.observations)
        : v.source === 'similar'
          ? tx('相近任务 {0} 次', v.observations)
          : tx('暂无匹配记录')
  return { rate, manual, provenance, seconds, fastest, slowest, missing, segments }
}
