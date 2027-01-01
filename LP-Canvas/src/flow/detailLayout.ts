import { cardHeight, detailHeight, detailSize, height, width, type StageBlock } from './dimensions.ts'
import type { Block } from './types.ts'

// Only a visual projection. Opening a card should neither dirty the workflow
// nor serialize the temporary offsets into a training request.
export type RowPreview = { id: string; rows: number }
export function detailLayout(
  nodes: Block[],
  counts: ReadonlyMap<string, number>,
  preview?: RowPreview,
  unfolded?: string,
): StageBlock[] {
  if (!counts.size && !unfolded) return nodes
  const shifted = new Map<string, StageBlock>()
  for (const n of [...nodes].sort((a, b) => a.y - b.y)) {
    const limit = preview?.id === n.id ? preview.rows : n.card_rows
    const rows = n.folded || limit === 0 ? 0 : (counts.get(n.id) ?? 0)
    let y = n.y
    for (const prior of shifted.values()) {
      if (n.x >= prior.x + width(prior) || n.x + width(n) <= prior.x) continue
      y = Math.max(y, prior.y + height(prior) + 24)
    }
    if (rows || y !== n.y || n.id === unfolded) {
      const shown: StageBlock = { ...n, y }
      if (rows) shown[detailHeight] = cardHeight(n) + detailSize(rows, limit)
      shifted.set(n.id, shown)
    }
  }
  return nodes.map((n) => shifted.get(n.id) ?? n)
}

export function commitPositions(nodes: Block[], dragged: ReadonlyMap<string, Block>) {
  return nodes.map((n) => {
    const position = dragged.get(n.id)
    return position ? { ...n, x: position.x, y: position.y } : n
  })
}
