import { tx, messageMap } from '../i18n/core.ts'
import type { Progress } from './protocol.ts'

export const metrics = messageMap({
  loss: '损失曲线',
  validation_loss: '验证损失',
  grad_norm: '梯度范数',
  lr: '学习率',
  it_per_sec: '训练速度（it/s）',
  images_per_sec: '图片吞吐（张/s）',
  allocated_mib: '已分配显存（MiB）',
  reserved_mib: '已保留显存（MiB）',
})
export type Metric = keyof typeof metrics
export function metricLabels(mode?: Progress['slider_mode']) {
  if (!mode) return metrics
  return { ...metrics, images_per_sec: mode === 'paired' ? tx('配对吞吐（对/s）') : tx('噪声样本（份/s）') }
}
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
// Events and metric samples share step order, but can be sparse or repeated.
export function lowerBound(rows: readonly { step: number }[], step: number, lo = 0, hi = rows.length) {
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (rows[mid].step < step) lo = mid + 1
    else hi = mid
  }
  return lo
}

export function wheelWindow(
  full: Interval,
  view: Interval,
  event: Pick<WheelEvent, 'deltaX' | 'deltaY' | 'clientX' | 'shiftKey'>,
  rect: Pick<DOMRect, 'left' | 'width'>,
) {
  if (!rect.width) return
  const { deltaX, deltaY, clientX, shiftKey } = event
  const span = view.end - view.start
  const zoomed = view.start !== full.start || view.end !== full.end
  if (shiftKey || Math.abs(deltaX) > Math.abs(deltaY)) {
    const delta = deltaX || deltaY
    if (!zoomed || !delta) return
    const offset = Math.sign(delta) * Math.max(1, (span * Math.abs(delta)) / rect.width)
    return windowAt(full, view.start + offset, span)
  }
  // Let the parent scroll normally at the zoom limits.
  if (!deltaY || (deltaY > 0 && !zoomed) || (deltaY < 0 && span <= 1)) return
  const x = ((clientX - rect.left) / rect.width) * width
  const anchor = Math.min(1, Math.max(0, (x - margin) / (width - 2 * margin)))
  return zoomAt(full, view, deltaY < 0 ? 0.75 : 4 / 3, anchor)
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
// A nearly constant learning rate can have identical labels at four significant digits.
// Increase precision only for that visible interval. Keep the plot's true min/max.
export function axisTicks(min: number, max: number) {
  const stops = min === max ? [0.5] : [0, 0.25, 0.5, 0.75, 1]
  const values = stops.map((f) => max * (1 - f) + min * f)
  // At floating-point resolution it may only be possible to distinguish the endpoints.
  if (new Set(values).size !== values.length) {
    stops.splice(1, 3)
    values.splice(1, 3)
  }
  let digits = 4
  let labels = values.map((v) => v.toPrecision(digits))
  while (digits < 17 && new Set(labels).size < values.length) {
    digits++
    labels = values.map((v) => v.toPrecision(digits))
  }
  const ticks = stops.map((fraction, i) => {
    const label = labels[i]
    const compact = label.length > 9 ? values[i].toExponential(digits - 1) : label
    return {
      y: margin + (height - 2 * margin) * fraction,
      label: compact.length < label.length ? compact : label,
      middle: min !== max && fraction > 0 && fraction < 1,
    }
  })
  return { ticks, columns: Math.max(...ticks.map((t) => t.label.length)), digits: Math.max(digits, 6) }
}

// A display path through measured values. The tangent is zero at a turning
// point and cannot exceed either adjacent slope on a monotone interval.
// Control points stay inside each interval, so peaks never overshoot.
export function trendPath(points: Pick<Point, 'x' | 'y'>[]) {
  if (points.length < 2) return ''
  const pos = (x: number, y: number) => x.toFixed(2) + ',' + y.toFixed(2)
  const slope = (i: number) => {
    const a = points[i - 1],
      b = points[i]
    return b.x > a.x ? (b.y - a.y) / (b.x - a.x) : 0
  }
  let line = 'M' + pos(points[0].x, points[0].y)
  let current = slope(1),
    start = current
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1],
      b = points[i]
    const next = i + 1 < points.length ? slope(i + 1) : current
    const end = current * next > 0 ? Math.sign(current) * Math.min(Math.abs(current), Math.abs(next)) : 0
    const dx = (b.x - a.x) / 3
    // Avoid cubic commands for sub-pixel detail and repeated step numbers.
    line +=
      dx < 0.5
        ? 'L' + pos(b.x, b.y)
        : 'C' + pos(a.x + dx, a.y + dx * start) + ' ' + pos(b.x - dx, b.y - dx * end) + ' ' + pos(b.x, b.y)
    current = next
    start = end
  }
  return line
}

export function stepX(step: number, { start, end }: Interval) {
  return margin + (width - 2 * margin) * (start === end ? 0.5 : (step - start) / (end - start))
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
      x: stepX(p.step, { start, end }),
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
      return { points, at }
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
