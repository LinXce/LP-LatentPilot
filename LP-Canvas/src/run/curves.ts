import type { Progress } from './protocol.ts'

export const metrics = {
  loss: '损失曲线',
  validation_loss: '验证损失',
  grad_norm: '梯度范数',
  lr: '学习率',
  it_per_sec: '训练速度（it/s）',
  images_per_sec: '图片吞吐（张/s）',
}
export type Metric = keyof typeof metrics
export const width = 680,
  height = 129,
  margin = 6
export type Reading = { step: number; value: number }
export type Interval = { start: number; end: number }
type Point = Reading & { x: number; y: number }
export function series(rows: Progress[], metric: Metric) {
  const result: Reading[] = []
  for (const p of rows) {
    const value = p[metric]
    if (value != null && Number.isFinite(value) && Number.isFinite(p.step))
      result.push({ step: p.step, value })
  }
  return result
}

export function geometry(samples: Progress[][], metric: Metric) {
  return project(samples.map((list) => series(list, metric)))
}

export function extent(lines: Reading[][]): Interval | undefined {
  const live = lines.filter((line) => line.length)
  if (!live.length) return
  return {
    start: Math.min(...live.map((line) => line[0].step)),
    end: Math.max(...live.map((line) => line.at(-1)!.step)),
  }
}
export function windowAt(full: Interval, start: number, size: number): Interval {
  const span = Math.min(full.end - full.start, Math.max(1, Math.round(size)))
  const left = Math.max(full.start, Math.min(full.end - span, Math.round(start)))
  return { start: left, end: left + span }
}
export function zoomAt(full: Interval, view: Interval, scale: number, anchor: number) {
  const span = view.end - view.start
  const change =
    scale < 1 ? Math.min(span - 1, Math.round(span * scale)) : Math.max(span + 1, Math.round(span * scale))
  return windowAt(full, view.start + (span - change) * anchor, change)
}
function lowerBound(rows: Reading[], step: number) {
  let lo = 0,
    hi = rows.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (rows[mid].step < step) lo = mid + 1
    else hi = mid
  }
  return lo
}
// Keep both local extremes in chronological order. The full-resolution
// source stays available for zoom and exact cursor inspection.
function envelope(rows: Reading[], left: number, right: number) {
  if (right - left <= width * 2) return rows.slice(left, right)
  const result = [rows[left]]
  const stride = Math.ceil((right - left - 2) / width)
  for (let i = left + 1; i < right - 1; i += stride) {
    let high = i,
      low = i
    for (let j = i + 1; j < Math.min(i + stride, right - 1); j++) {
      if (rows[j].value > rows[high].value) high = j
      if (rows[j].value < rows[low].value) low = j
    }
    result.push(rows[Math.min(high, low)])
    if (high !== low) result.push(rows[Math.max(high, low)])
  }
  result.push(rows[right - 1])
  return result
}
export function project(source: Reading[][], view = extent(source)) {
  if (!view) return
  const { start, end } = view
  const lines = source.map((rows) => envelope(rows, lowerBound(rows, start), lowerBound(rows, end + 1)))
  let min = Infinity,
    max = -Infinity
  for (const rows of lines)
    for (const row of rows) {
      min = Math.min(min, row.value)
      max = Math.max(max, row.value)
    }
  if (!Number.isFinite(min)) return
  function xy(p: Reading): Point {
    return {
      ...p,
      x: margin + (width - 2 * margin) * (start === end ? 0.5 : (p.step - start) / (end - start)),
      y: margin + (height - 2 * margin) * (max === min ? 0.5 : (max - p.value) / (max - min)),
    }
  }
  return {
    min,
    max,
    start,
    end,
    lines: lines.map((rows, i) => {
      const points = rows.map(xy)
      function at(x: number) {
        const step = start + ((x - margin) / (width - 2 * margin)) * (end - start)
        const raw = source[i]
        const next = lowerBound(raw, step)
        const candidates = raw
          .slice(Math.max(0, next - 1), next + 1)
          .filter((p) => p.step >= start && p.step <= end)
        return closest(candidates.map(xy), x)
      }
      return { points, at, d: points.map((p) => p.x.toFixed(2) + ',' + p.y.toFixed(2)).join(' ') }
    }),
  }
}

// Only show real measurements. Never interpolate a missing validation or a resumed interval.
export function closest(points: Point[], x: number) {
  if (!points.length) return
  let lo = 0,
    hi = points.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (points[mid].x < x) lo = mid + 1
    else hi = mid
  }
  return lo > 0 && x - points[lo - 1].x < points[lo].x - x ? points[lo - 1] : points[lo]
}
