import assert from 'node:assert/strict'
import test from 'node:test'
import { example, link, newBlock, offline } from '../src/flow/graph.ts'
import { bounds, fit, resizedView, layout, width, height, curve, pinAt } from '../src/flow/visual.ts'
import type { Workflow } from '../src/flow/types.ts'
import { detailHeight, placeCard, type StageBlock } from '../src/flow/dimensions.ts'

test('overview bounds include scaled cards and folded heights on negative coordinates', () => {
  assert.deepEqual(bounds([]), { x: 0, y: 0, w: 560, h: 380 })
  const cards: StageBlock[] = [
    { ...newBlock('model', -960, -840), card_width: 320, card_scale: 1.5, [detailHeight]: 360 },
    { ...newBlock('state', -816, -500), folded: true, card_scale: 1.25 },
  ]
  assert.deepEqual(bounds(cards), { x: -960, y: -840, w: 480, h: 540 })
  cards[1].y = -248
  assert.deepEqual(bounds(cards), { x: -960, y: -840, w: 480, h: 652 })
})

test('switching the resume mode keeps the card footprint and clearance below it', () => {
  const weights = newBlock('weights', 0, 0)
  const resume = { ...weights, kind: 'state' }
  assert.equal(height(resume), height(weights))
  assert.equal(width(resume), width(weights))
})

test('inserting at a free point preserves it, repeated adds avoid scaled, expanded and folded cards', () => {
  const cards: StageBlock[] = [
    { ...newBlock('model', 0, 0), card_width: 312, card_scale: 1.15, [detailHeight]: 450 },
    { ...newBlock('state', 0, -90), folded: true },
    { ...newBlock('train', -300, -20), card_width: 260 },
  ]
  const original = cards.map((n) => [n.x, n.y])
  assert.deepEqual(placeCard(cards, newBlock('weights', 640, -300)), { x: 640, y: -300 })
  for (let i = 0; i < 18; i++) {
    const child = newBlock(['int8_kernel', 'state', 'weights', 'train'][i % 4], 42, 65)
    Object.assign(child, placeCard(cards, child))
    assert.ok(
      cards.every(
        (n) =>
          n.x + width(n) + 24 <= child.x ||
          child.x + width(child) + 24 <= n.x ||
          n.y + height(n) + 24 <= child.y ||
          child.y + height(child) + 24 <= n.y,
      ),
    )
    cards.push(child)
  }
  assert.deepEqual(
    cards.slice(0, 3).map((n) => [n.x, n.y]),
    original,
  )
})

function checkGeometry(w: Workflow) {
  const { nodes } = offline.capabilities
  const byId = new Map(w.nodes.map((n) => [n.id, n]))
  for (const e of w.edges) {
    const u = byId.get(e.source)!,
      v = byId.get(e.target)!
    const start = pinAt(u, nodes[u.kind], { node: u.id, side: 'out', id: e.out })
    const end = pinAt(v, nodes[v.kind], { node: v.id, side: 'in', id: e.port })
    const path = curve(start, end)
    const [x0, y0, x1, y1, x2, y2, x3, y3] = path.match(/-?[\d.]+/g)!.map(Number)
    for (let i = 0; i <= 96; i++) {
      const t = i / 96,
        r = 1 - t
      const x = x0 * r ** 3 + 3 * r * r * t * x1 + 3 * r * t * t * x2 + x3 * t ** 3
      const y = y0 * r ** 3 + 3 * r * r * t * y1 + 3 * r * t * t * y2 + y3 * t ** 3
      for (const n of w.nodes) {
        if (n === u || n === v) continue
        assert.ok(
          x <= n.x - 6 || x >= n.x + width(n) + 6 || y <= n.y - 6 || y >= n.y + height(n) + 6,
          u.kind + ' passes through ' + n.kind,
        )
      }
    }
  }
}
test('TOML layout and optional branches leave each train input unobstructed and preserve subset ordering', () => {
  for (let mask = 0; mask < 16; mask++)
    for (const count of [1, 2, 3]) {
      const w = example()
      for (let j = 1; j < count; j++) {
        const n = newBlock('subset', 0, 0)
        w.nodes.push(n)
        w.edges.push(link(n.id, 'dataset', 'subset'))
      }
      for (const [i, kind] of ['optimizer', 'runtime', 'sample', 'state'].entries())
        if (mask & (1 << i)) {
          w.nodes.push(newBlock(kind, 0, 0, {}, kind))
          w.edges.push(link(kind, 'train', kind === 'state' ? 'initial' : kind, kind))
        }
      const original = structuredClone(w)
      const nodes = layout(w)
      assert.deepEqual(original, w)
      assert.deepEqual(
        nodes.map((n) => n.id),
        w.nodes.map((n) => n.id),
      )
      assert.deepEqual(layout({ ...w, nodes }), nodes)
      checkGeometry({ ...w, nodes })
    }
})

test('compact layouts keep late input wires above the next card alongside all result views', () => {
  for (const first of ['loss', 'ema']) {
    const w = example()
    for (const kind of [first, 'grad_monitor']) {
      w.nodes.push(newBlock(kind, 0, 0, {}, kind))
      w.edges.push(link(kind, 'train', kind))
    }
    for (const [kind, port] of [
      ['chart', 'metrics'],
      ['gallery', 'previews'],
      ['artifacts', 'artifacts'],
    ]) {
      w.nodes.push(newBlock(kind, 0, 0, {}, kind))
      w.edges.push(link('train', kind, port))
    }
    checkGeometry({ ...w, nodes: layout(w) })
  }
})

test('expanded training inputs stay clear of each other and keep controls visible on a desktop', () => {
  const w = example()
  for (const kind of ['runtime', 'batch', 'noise', 'loss', 'ema', 'grad_monitor']) {
    w.nodes.push(newBlock(kind, 0, 0, {}, kind))
    w.edges.push(link(kind, 'train', kind))
  }
  w.nodes = layout(w)
  checkGeometry(w)
  for (const a of w.nodes)
    for (const b of w.nodes) {
      if (a !== b)
        assert.ok(
          a.x + width(a) <= b.x ||
            b.x + width(b) <= a.x ||
            a.y + height(a) <= b.y ||
            b.y + height(b) <= a.y,
          a.kind + ' overlaps ' + b.kind,
        )
    }
  assert.ok(fit(w.nodes, 920, 805).zoom >= 0.46)
})

test('a fitted draft opens to the whole graph at the new window size, manual views keep their zoom', () => {
  const { nodes } = example()
  const wide = { w: 984, h: 928 }
  const small = { w: 622, h: 628 }
  const original = fit(nodes, wide.w, wide.h)
  const compact = fit(nodes, small.w, small.h)
  assert.ok(compact.zoom < original.zoom)
  assert.deepEqual(resizedView(nodes, original, wide, small), compact)
  assert.deepEqual(resizedView(nodes, compact, small, wide), original)
  const panned = { ...original, x: original.x + 2 }
  assert.equal(resizedView(nodes, panned, wide, small).zoom, panned.zoom)
  const magnified = { ...original, zoom: original.zoom * 1.25 }
  assert.equal(resizedView(nodes, magnified, wide, small).zoom, magnified.zoom)
  assert.equal(resizedView(nodes, original, wide, wide), original)
})

test('opening and closing the monitor keeps a small off-centre graph visible, magnified views keep their centre', () => {
  const w = example(),
    prev = { w: 920, h: 806 },
    next = { w: 920, h: 473 }
  const view = { x: 45, y: 30, zoom: 0.35 }
  const v = resizedView(w.nodes, view, prev, next)
  assert.ok(v.y > 0 && v.y + 660 * v.zoom <= next.h)
  assert.equal(v.zoom, view.zoom)
  const original = resizedView(w.nodes, v, next, prev)
  assert.ok(Math.abs(original.y - view.y) < 0.001)
  assert.equal(original.x, view.x)
  const large = resizedView(w.nodes, { ...view, y: -234, zoom: 2 }, prev, next)
  assert.equal(large.y, -234 + (next.h - prev.h) / 2)
})
