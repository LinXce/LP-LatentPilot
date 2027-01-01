import assert from 'node:assert/strict'
import test from 'node:test'
import { newBlock } from '../src/flow/graph.ts'
import { cardHeight, detailHeight, height, rowLimit } from '../src/flow/dimensions.ts'
import { detailLayout, commitPositions } from '../src/flow/detailLayout.ts'

test('expanded cards displace only obstructed columns, including subsequent cards', () => {
  const nodes = [
    newBlock('adapter', 0, 0, {}, 'a'),
    newBlock('dataset', 12, 235, {}, 'b'),
    newBlock('optimizer', 0, 460, {}, 'c'),
    newBlock('runtime', 270, 0, {}, 'd'),
    newBlock('sample', 0, 2000, {}, 'e'),
  ]
  const before = structuredClone(nodes)
  const [a, b, c, d, e] = detailLayout(
    nodes,
    new Map([
      ['a', 8],
      ['b', 3],
    ]),
  )
  assert.equal(height(a), cardHeight(a) + 5 * 38 + 6)
  assert.equal(height(b), cardHeight(b) + 3 * 38 + 6)
  assert.equal(b.y, height(a) + 24)
  assert.equal(c.y, b.y + height(b) + 24)
  assert.equal(d, nodes[3])
  assert.equal(e, nodes[4])
  assert.deepEqual(nodes, before)
  assert.equal(detailLayout(nodes, new Map()), nodes)
  assert.equal(rowLimit(newBlock('new_lora', 0, 0)), 3)
  assert.equal(rowLimit(newBlock('muon_kernel', 0, 0)), 4)
})

test('locating a main field makes room for the unfolded node without opening its extra settings', () => {
  const nodes = [newBlock('adapter', 0, 0, {}, 'a'), newBlock('optimizer', 0, 72, {}, 'b')]
  const [a, b] = detailLayout(nodes, new Map(), undefined, 'a')
  assert.equal(height(a), cardHeight(a))
  assert.equal(b.y, height(a) + 24)
  assert.equal(nodes[1].y, 72)
})

test('folding hides details and a drag commits only coordinates, never display properties', () => {
  const nodes = [newBlock('runtime', 0, 0, {}, 'a'), newBlock('optimizer', 0, 230, {}, 'b')]
  const folded = [{ ...nodes[0], folded: true }, nodes[1]]
  const counts = new Map([['a', 20]])
  const hidden = detailLayout(folded, counts)
  assert.equal(height(hidden[0]), 48)
  assert.equal(hidden[1], nodes[1])
  const [a, b] = detailLayout(nodes, counts)
  assert.ok(b.y > nodes[1].y)
  const result = commitPositions(nodes, new Map([['a', { ...a, x: 333, y: 75 }]]))
  assert.equal(result[1], nodes[1])
  assert.deepEqual(result[0], { ...nodes[0], x: 333, y: 75 })
  assert.equal(detailHeight in result[0], false)
})
