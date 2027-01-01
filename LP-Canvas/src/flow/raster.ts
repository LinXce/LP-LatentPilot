import type { View } from './types.ts'

interface Size {
  w: number
  h: number
}

export interface BufferView extends Size {
  x: number
  y: number
  z: number
}

// Project the current viewport into the old bitmap. Reuse it only when it
// covers every edge. Allow slight rescaling during a gesture, then draw at
// the exact requested zoom when the last wheel or pinch event settles.
export function rasterWindow(view: View, size: Size, zooming: boolean, prev?: BufferView): BufferView {
  const { x, y, zoom: z } = view
  const { w, h } = size
  const margin = 200
  if (prev && prev.w === w + 2 * margin && prev.h === h + 2 * margin) {
    const k = prev.z / z,
      left = prev.x - x * k,
      top = prev.y - y * k
    if (
      (k === 1 || (zooming && k > 0.83 && k < 1.2)) &&
      left > 4 &&
      left + w * k < prev.w - 4 &&
      top > 4 &&
      top + h * k < prev.h - 4
    )
      return prev
  }
  return { x: x + margin, y: y + margin, z, w: w + 2 * margin, h: h + 2 * margin }
}
