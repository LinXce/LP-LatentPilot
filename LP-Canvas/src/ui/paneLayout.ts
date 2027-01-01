export type Pane = 'menu' | 'library' | 'inspector'
export type PaneWidths = Record<Pane, number>
export type WidthRange = { min: number; max: number; width: number }

function range(min: number, max: number, preferred: number, fallback: number): WidthRange {
  min = Math.min(min, max)
  const desired = Number.isFinite(preferred) && preferred > 0 ? preferred : fallback
  return { min, max, width: Math.max(min, Math.min(max, Math.round(desired))) }
}

// A narrow window can temporarily restrict the saved widths. Never persist
// those limits, so returning to a larger display restores the original layout.
export function paneLayout(
  viewport: number,
  stored: PaneWidths,
  open: Record<Pane, boolean>,
): Record<Pane, WidthRange> {
  const overlay = viewport < 900
  const slim = viewport <= 560 ? 46 : 58
  const railOverlay = viewport <= 1100
  const railLimit = railOverlay ? viewport - 20 : viewport - 920
  const menu = range(164, Math.max(1, Math.min(320, railLimit)), stored.menu, 174)
  const panels = Math.max(1, viewport - (open.menu && !railOverlay ? menu.width : slim))
  const limit = overlay ? Math.floor(panels * 0.95) : panels - 336
  const library = range(
    166,
    Math.min(420, limit),
    stored.library,
    overlay ? 224 : viewport <= 1250 ? 182 : 202,
  )
  const inspector = range(
    258,
    Math.min(600, limit),
    stored.inspector,
    Math.max(282, Math.min(360, viewport * 0.215)),
  )
  if (!overlay) {
    const visible = []
    if (open.library) visible.push(library)
    if (open.inspector) visible.push(inspector)
    let spare = limit - visible.reduce((sum, pane) => sum + pane.width, 0)
    for (const pane of visible) {
      if (spare >= 0) break
      const release = Math.min(pane.width - pane.min, -spare)
      pane.width -= release
      spare += release
    }
    for (const pane of visible) pane.max = Math.min(pane.max, pane.width + spare)
    if (!railOverlay && open.menu) menu.max = Math.min(menu.max, menu.width + spare)
  }
  return { menu, library, inspector }
}
