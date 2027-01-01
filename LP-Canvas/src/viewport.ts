import type { Point, View } from './flow/types.ts'

export function inWorld(v: View, p: Point): Point {
  return { x: (p.x - v.x) / v.zoom, y: (p.y - v.y) / v.zoom }
}

// Keep the same world point under the cursor, including at either zoom limit.
// During a two-finger gesture that point moves with the midpoint of the touches.
export function scaledAt(v: View, zoom: number, anchor: Point, at = anchor): View {
  if (v.zoom === zoom && anchor.x === at.x && anchor.y === at.y) return v
  const w = inWorld(v, anchor)
  return { zoom, x: at.x - w.x * zoom, y: at.y - w.y * zoom }
}

type ClientPoint = Pick<MouseEvent, 'clientX' | 'clientY'>
export function touchPair(touches: ReadonlyMap<number, ClientPoint>, local: (point: ClientPoint) => Point) {
  const [a, b] = touches.values()
  return {
    distance: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY),
    midpoint: local({ clientX: (a.clientX + b.clientX) / 2, clientY: (a.clientY + b.clientY) / 2 }),
  }
}

export function betweenViews(start: View, end: View, progress: number): View {
  if (progress >= 1) return end
  if (progress <= 0) return start
  const t = 1 - (1 - progress) ** 3
  return {
    x: start.x + (end.x - start.x) * t,
    y: start.y + (end.y - start.y) * t,
    zoom: start.zoom + (end.zoom - start.zoom) * t,
  }
}
