import type { Point, View } from '../flow/types.ts'
import { scaledAt } from '../viewport.ts'

type Bounds = Pick<DOMRect, 'width' | 'height'>

// Image coordinates are relative to the stage center. At 1× the entire photo
// fits. A narrow axis must stay centered until it actually fills the viewport.
export function limitPhoto(view: View, aspect: number, bounds: Bounds): View {
  const { width, height } = bounds
  if (aspect <= 0 || !width || !height) return view
  if (view.zoom === 1) return view.x || view.y ? { x: 0, y: 0, zoom: 1 } : view
  const fit = Math.min(width / aspect, height) * view.zoom
  const limit = (value: number, surplus: number) => {
    if (surplus <= 0) return 0
    const edge = surplus / 2
    return Math.min(edge, Math.max(-edge, value))
  }
  const x = limit(view.x, fit * aspect - width)
  const y = limit(view.y, fit - height)
  return x === view.x && y === view.y ? view : { x, y, zoom: view.zoom }
}

export function zoomPhoto(
  view: View,
  factor: number,
  aspect: number,
  bounds: Bounds,
  anchor: Point,
  at = anchor,
) {
  const zoom = Math.min(8, Math.max(1, view.zoom * factor))
  return limitPhoto(scaledAt(view, zoom, anchor, at), aspect, bounds)
}
