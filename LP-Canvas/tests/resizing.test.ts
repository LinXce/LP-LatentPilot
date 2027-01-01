import assert from 'node:assert/strict'
import test from 'node:test'
import { example, offline, readWorkflow } from '../src/flow/graph.ts'
import { detailLayout } from '../src/flow/detailLayout.ts'
import { cardWidth, cardHeight, shownRows, height, width } from '../src/flow/dimensions.ts'
import { pinAt, layout, bounds } from '../src/flow/visual.ts'
import { differences, exchange } from '../src/flow/documents.ts'
import { paneLayout } from '../src/ui/paneLayout.ts'

test('responsive columns leave space for the graph without changing preferences', () => {
  const stored = { menu: 320, library: 420, inspector: 600 }
  for (const viewport of [320, 360, 560, 780, 899, 900, 980, 1100, 1101, 1159, 1240, 1366, 1750]) {
    for (let mask = 0; mask < 8; mask++) {
      const open = { menu: !!(mask & 1), library: !!(mask & 2), inspector: !!(mask & 4) }
      const result = paneLayout(viewport, stored, open)
      for (const pane of Object.values(result)) assert.ok(pane.min <= pane.width && pane.width <= pane.max)
      const studio =
        viewport - (open.menu && viewport > 1100 ? result.menu.width : viewport <= 560 ? 46 : 58)
      if (viewport < 900) {
        assert.ok(result.inspector.width < studio && result.library.width < studio)
      } else {
        const graph =
          studio - (open.library ? result.library.width : 0) - (open.inspector ? result.inspector.width : 0)
        assert.ok(graph >= 336)
        for (const key of ['library', 'inspector', 'menu'] as const) {
          if (!open[key] || (key === 'menu' && viewport <= 1100)) continue
          assert.ok(graph - result[key].max + result[key].width >= 336)
        }
      }
    }
  }
  const wide = paneLayout(1920, stored, { menu: true, inspector: true, library: true })
  assert.deepEqual([wide.menu.width, wide.library.width, wide.inspector.width], [320, 420, 600])
  const reset = paneLayout(
    1440,
    { menu: 0, library: -9, inspector: NaN },
    { menu: true, library: true, inspector: true },
  )
  assert.deepEqual([reset.menu.width, reset.library.width, reset.inspector.width], [174, 202, 310])
})

test('manual detail row limits work at any card scale and follow changing field counts', () => {
  const nodes = example().nodes
  const host = nodes.find((n) => n.id === 'adapter')!
  host.card_rows = 'all'
  host.card_scale = 1.3
  const counts = new Map([[host.id, 8]])
  const before = structuredClone(nodes)
  const expanded = detailLayout(nodes, counts)
  const card = expanded.find((n) => n.id === host.id)!
  assert.equal(width(card), cardWidth(card) * 1.3)
  assert.equal(shownRows(card), 8)
  assert.equal(height(card), (cardHeight(card) + 8 * 38 + 6) * 1.3)
  assert.ok(expanded.find((n) => n.id === 'dataset')!.y >= card.y + height(card))
  const preview = detailLayout(nodes, counts, { id: host.id, rows: 2 })
  assert.equal(shownRows(preview[1]), 2)
  assert.equal(shownRows(detailLayout(nodes, counts, { id: host.id, rows: 0 })[1]), 0)
  counts.set(host.id, 12)
  assert.equal(shownRows(detailLayout(nodes, counts)[1]), 12)
  assert.deepEqual(nodes, before)
  host.card_rows = 6
  assert.equal(shownRows(detailLayout(nodes, counts)[1]), 6)
  counts.set(host.id, 3)
  assert.equal(shownRows(detailLayout(nodes, counts)[1]), 3)
  host.folded = true
  assert.equal(height(detailLayout(nodes, counts)[1]), 48 * 1.3)
})

test('sockets, auto layout and workflow round trip use card dimensions without changing training fields', () => {
  const w = example()
  const original = structuredClone(w)
  for (const [i, n] of w.nodes.entries()) {
    n.card_scale = [2, 1.65, 1.1, 0.65, 1.6, 1.9][i]
    n.card_width = [220, 420, 640, 300, 280, 510][i]
    n.card_rows = i % 2 ? 'all' : 4
  }
  const written = exchange(w, offline.capabilities.engine_version)
  const restored = readWorkflow(JSON.stringify(written))
  assert.deepEqual(differences(original, restored, w.target), [])
  assert.deepEqual(restored.nodes, w.nodes)
  const placed = layout(restored)
  assert.deepEqual(layout({ ...restored, nodes: placed }), placed)
  const box = bounds(placed)
  for (const a of placed) {
    const spec = offline.capabilities.nodes[a.kind]
    assert.ok(a.x + width(a) <= box.x + box.w && a.y + height(a) <= box.y + box.h)
    for (const side of ['in', 'out'] as const) {
      for (const port of side === 'out' ? spec.outputs : spec.inputs) {
        const pin = { node: a.id, side, id: port.id }
        const p = pinAt(a, spec, pin)
        const natural = pinAt({ ...a, card_scale: 1 }, spec, pin)
        assert.equal(p.x, a.x + (side === 'in' ? 0 : width(a)))
        assert.equal(p.y, a.y + (natural.y - a.y) * a.card_scale!)
      }
    }
    for (const b of placed) {
      if (a === b) continue
      assert.ok(
        a.x + width(a) <= b.x || b.x + width(b) <= a.x || a.y + height(a) <= b.y || b.y + height(b) <= a.y,
      )
    }
  }
  for (const attrs of [
    { card_scale: 0 },
    { card_scale: 2.2 },
    { card_scale: '1' },
    { card_width: 219 },
    { card_width: 641 },
    { card_width: 313.5 },
    { card_rows: 1.2 },
    { card_rows: 0 },
    { card_rows: 'eight' },
  ]) {
    const broken = example()
    Object.assign(broken.nodes[0], attrs)
    assert.throws(() => readWorkflow(JSON.stringify(broken)), /节点外观/)
  }
})
