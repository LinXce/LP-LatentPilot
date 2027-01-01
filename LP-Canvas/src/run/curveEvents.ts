import { stepX, width, margin, type Interval } from './curves.ts'

export const categories = {
  export: { label: '权重', color: 'var(--a)' },
  checkpoint: { label: '检查点', color: 'var(--success)' },
  sample: { label: '采样', color: 'var(--warn)' },
  validation: { label: '验证', color: 'var(--sub)' },
  memory: { label: '显存调度', color: 'var(--fg)' },
  live: { label: '训练控制', color: 'var(--muted)' },
}
export type Category = keyof typeof categories
export type EventRecord = {
  event: string
  seq: number
  step?: number
  ema?: boolean
  purpose?: string
  index?: number
  live?: { step?: number; pending?: string }
  message?: string
  validation_loss?: number
}
export type Marker = { step: number; seq: number; category: Category; label: string }
export type StepEvents = { step: number; items: Marker[] }

const purposes: Record<string, string> = {
  stop: '停止时',
  disk: '磁盘保护',
  timer: '定时',
  final: '最终',
  manual: '手动',
  validation: '验证中断',
}
export function marker(row: EventRecord): Marker | undefined {
  const { seq, event } = row
  const step = event === 'live' ? row.live?.step : row.step
  if (step == null || !Number.isSafeInteger(step) || step < 0 || !Number.isSafeInteger(seq) || seq <= 0)
    return
  const item = (category: Category, label: string): Marker => ({ step, seq, category, label })
  switch (event) {
    case 'export':
      return item('export', row.ema ? 'EMA 权重' : '普通权重')
    case 'checkpoint': {
      const reason = row.purpose && Object.hasOwn(purposes, row.purpose) ? purposes[row.purpose] : ''
      return item('checkpoint', reason ? reason + '保存检查点' : '续训检查点')
    }
    case 'sample':
      return item('sample', '采样')
    case 'sample_error':
      return item('sample', '采样失败')
    case 'progress':
      if (row.validation_loss != null && Number.isFinite(row.validation_loss))
        return item('validation', '验证损失 ' + row.validation_loss.toPrecision(5))
      break
    case 'activation_policy':
    case 'residency':
      return item(
        'memory',
        String(row.message || (event === 'activation_policy' ? '激活缓存调整' : '权重驻留调整')).slice(
          0,
          240,
        ),
      )
    case 'live':
      if (row.live?.pending === '' && row.message) return item('live', String(row.message).slice(0, 240))
  }
}

// Group repeated samples at a step, keeping the actual log cursor of the first one.
export function groupMarkers(events: Marker[], hidden: ReadonlySet<Category>): StepEvents[] {
  const groups = new Map<number, StepEvents>()
  const counts = new Map<Marker, number>()
  for (const e of events) {
    if (hidden.has(e.category)) continue
    let group = groups.get(e.step)
    if (!group) {
      group = { step: e.step, items: [] }
      groups.set(e.step, group)
    }
    if (e.category === 'sample') {
      const first = group.items.find((m) => m.label === e.label)
      if (first) {
        counts.set(first, (counts.get(first) ?? 1) + 1)
        continue
      }
    }
    group.items.push(e)
  }
  for (const [first, n] of counts) {
    const items = groups.get(first.step)!.items
    items[items.indexOf(first)] = { ...first, label: first.label + ' ' + n + ' 张' }
  }
  return Array.from(groups.values()).sort((a, b) => a.step - b.step)
}

export function eventClusters(groups: StepEvents[], view: Interval, pixels: number) {
  const clusters: { x: number; first: StepEvents; end: number; count: number }[] = []
  function lowerBound(step: number, lo = 0, hi = groups.length) {
    while (lo < hi) {
      const mid = (lo + hi) >>> 1
      if (groups[mid].step < step) lo = mid + 1
      else hi = mid
    }
    return lo
  }
  // Pan and live updates only visit drawable markers, even when an event
  // was recorded on every step of a long run.
  const gap = (23 * width * (view.end - view.start)) / ((width - 2 * margin) * Math.max(64, pixels))
  const stop = lowerBound(view.end + 1)
  for (let i = lowerBound(view.start); i < stop;) {
    const first = groups[i]
    const x = stepX(first.step, view)
    const next = lowerBound(first.step + gap, i + 1, stop)
    clusters.push({ x, first, end: groups[next - 1].step, count: next - i })
    i = next
  }
  return clusters
}
