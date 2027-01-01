import type { Block } from './types.ts'

// Card internals use their natural CSS dimensions. The graph, sockets and
// miniature views use world coordinates, independently of viewport zoom.
export const minCardPercent = 65
export const maxCardPercent = 200
export const validCardScale = (s: unknown): s is number =>
  typeof s === 'number' && s >= minCardPercent / 100 && s <= maxCardPercent / 100
export const cardScale = (n: Block) => n.card_scale ?? 1
export const defaultCardWidth = (n: Block) => (n.kind === 'train' ? 270 : 236)
export const minCardWidth = (n: Block) => (n.kind === 'train' ? 252 : 220)
export const maxCardWidth = 640
export const cardWidth = (n: Block) => n.card_width ?? defaultCardWidth(n)
export const width = (n: Block) => cardWidth(n) * cardScale(n)
// Use the same dimensions for hit testing, automatic layout and SVG sockets.
const heights = new Map<string, number>()
for (const [px, kinds] of [
  [136, 'value dit text_encoder tokenizer vae attention_kernel norm_kernel transfer'],
  // The two start modes share a footprint so a switch cannot cover the next card.
  [176, 'int8_kernel state weights'],
  [
    208,
    'adapter layer_group layers kernels model subset runtime checkpoint schedule noise loss caption validation prompts dtypes warmup',
  ],
  [210, 'preview plan_preview batch cache'],
  [244, 'new_lora optimizer output precision sample muon_kernel slider train_stage'],
  [282, 'statistics'],
  [420, 'train'],
] as const)
  for (const kind of kinds.split(' ')) heights.set(kind, px)
// View-only sizes must never enter a workflow, a task snapshot or undo history.
export const detailHeight = Symbol('detailHeight')
export const detailRowLimit = 5
export const detailRowPitch = 38
export const detailSize = (count: number, limit: Block['card_rows'] = detailRowLimit) =>
  (limit === 'all' ? count : Math.min(count, limit)) * detailRowPitch + 6
export type StageBlock = Block & { [detailHeight]?: number }
export const cardHeight = (n: Block) => heights.get(n.kind) ?? 176
export const naturalHeight = (n: StageBlock) => (n.folded ? 48 : (n[detailHeight] ?? cardHeight(n)))
export const shownRows = (n: StageBlock) =>
  n[detailHeight] && !n.folded ? Math.round((n[detailHeight] - cardHeight(n) - 6) / detailRowPitch) : 0
export const height = (n: StageBlock) => naturalHeight(n) * cardScale(n)
export const rowLimit = (n: Block) =>
  n.kind === 'train'
    ? 2
    : n.kind === 'new_lora'
      ? 3
      : cardHeight(n) >= 244
        ? 4
        : cardHeight(n) >= 208
          ? 3
          : 2

export function freeColumnY(nodes: Block[], child: Block) {
  const column = nodes.filter((n) => child.x < n.x + width(n) + 34 && child.x + width(child) + 34 > n.x)
  let y = child.y
  for (const n of column.sort((a, b) => a.y - b.y)) {
    if (y + height(child) + 30 <= n.y) break
    y = Math.max(y, n.y + height(n) + 30)
  }
  return y
}

// A cell's top left cannot fall inside any of these expanded rectangles.
// Project onto nearby edges only when the requested drop point is occupied.
export function placeCard(nodes: readonly Block[], child: Block) {
  const gap = 24
  const w = width(child),
    h = height(child)
  const boxes = nodes.map((n) => ({
    left: Math.floor(n.x - w - gap),
    right: Math.ceil(n.x + width(n) + gap),
    top: Math.floor(n.y - h - gap),
    bottom: Math.ceil(n.y + height(n) + gap),
  }))
  const { x, y } = child
  if (!boxes.some((b) => x > b.left && x < b.right && y > b.top && y < b.bottom)) return { x, y }
  boxes.sort((a, b) => a.top - b.top)
  const columns = new Set([x, ...boxes.flatMap((b) => [b.right, b.left])])
  let best = { x, y },
    distance = Infinity
  for (const col of [...columns].sort((a, b) => Math.abs(a - x) - Math.abs(b - x))) {
    const dx = (col - x) ** 2
    if (dx >= distance) break
    // The free interval nearest y ends either just above or just below the
    // contiguous set of obstacles covering y in this column.
    let above = y,
      below = y
    for (const b of boxes)
      if (col > b.left && col < b.right && below > b.top && below < b.bottom) below = b.bottom
    for (let i = boxes.length - 1; i >= 0; i--) {
      const b = boxes[i]
      if (col > b.left && col < b.right && above > b.top && above < b.bottom) above = b.top
    }
    const row = below - y <= y - above ? below : above
    const score = dx + (row - y) ** 2
    if (score < distance) {
      distance = score
      best = { x: col, y: row }
    }
  }
  return best
}
