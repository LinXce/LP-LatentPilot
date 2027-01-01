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
type Reading = { step: number; value: number }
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
  const lines = samples.map((list) => series(list, metric))
  const all = lines.flat()
  if (!all.length) return
  const values = all.map((p) => p.value),
    steps = all.map((p) => p.step)
  const min = Math.min(...values),
    max = Math.max(...values)
  const start = Math.min(...steps),
    end = Math.max(...steps)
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
    lines: lines.map((rows) => {
      const points = rows.map(xy)
      return { points, d: points.map((p) => p.x.toFixed(2) + ',' + p.y.toFixed(2)).join(' ') }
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
