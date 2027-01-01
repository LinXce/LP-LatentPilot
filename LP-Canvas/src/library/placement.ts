import type { Block } from '../flow/types.ts'
import { height, width } from '../flow/visual.ts'

// A batch shares one column. Sort obstructing cards once, then advance only
// downward so incoming order matches the dataset's subset links.
export function place(nodes: Block[], ...cards: Block[]) {
  if (!cards.length) return
  const x = cards[0].x,
    right = x + Math.max(...cards.map(width)) + 32
  const occupied = nodes.filter((n) => x < n.x + width(n) + 32 && right > n.x).sort((a, b) => a.y - b.y)
  let next = 0,
    y = cards[0].y
  for (const card of cards) {
    card.y = Math.max(card.y, y)
    const gap = height(card) + 28
    while (next < occupied.length && card.y + gap > occupied[next].y) {
      const prior = occupied[next++]
      card.y = Math.max(card.y, prior.y + height(prior) + 28)
    }
    nodes.push(card)
    y = card.y + gap
  }
}
