import type { Point, View } from './types.ts'

import { scaledAt } from '../viewport.ts'

export function zoomView(v: View, ratio: number, anchor: Point, at = anchor): View {
  return scaledAt(v, Math.max(0.14, Math.min(2.25, v.zoom * ratio)), anchor, at)
}

type Scroll = Pick<WheelEvent, 'deltaX' | 'deltaY' | 'deltaMode' | 'shiftKey' | 'ctrlKey'>
export function wheelView(v: View, e: Scroll, anchor: () => Point, pageHeight: number): View {
  const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? Math.max(1, pageHeight) : 1
  const dx = e.deltaX * unit,
    dy = e.deltaY * unit
  if (!dx && !dy) return v
  if (e.shiftKey || Math.abs(dx) > Math.abs(dy))
    return { ...v, x: v.x - (dx || dy), y: v.y - (dx ? dy : 0) }
  return zoomView(v, Math.exp(-Math.max(-110, Math.min(110, dy)) * (e.ctrlKey ? 0.009 : 0.002)), anchor())
}
