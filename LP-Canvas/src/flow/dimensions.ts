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
  [136, 'value dit text_encoder tokenizer vae int8_kernel attention_kernel transfer'],
  [
    208,
    'adapter layer_group layers kernels model subset runtime sample schedule noise loss caption validation prompts dtypes warmup',
  ],
  [210, 'preview plan_preview batch cache'],
  [244, 'new_lora optimizer output precision'],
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
