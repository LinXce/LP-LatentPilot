import assert from 'node:assert/strict'
import test from 'node:test'
import {
  butterflySummary,
  layerMatrix,
  type LayerRange,
  type LayerReport,
} from '../src/flow/trainingReport.ts'

const group = (index: number, blocks: number[], name: string): LayerRange => ({
  index,
  blocks,
  projections: [{ name, trainable: 512 }],
  rank: 4,
  alpha: 8,
  scale: 2,
  learning_rate: 0.01,
  next_lr: 0.005,
  trainable: 512 * (blocks.length || 1),
})

test('BOFT summary uses each resolved block shape once across projections and groups', () => {
  const first = group(1, [0], 'q')
  const second = group(2, [1], 'k')
  assert.equal(butterflySummary([first]), '')
  Object.assign(first.projections[0], { block_size: 8, stages: 3 })
  Object.assign(second.projections[0], { block_size: 8, stages: 2 })
  assert.equal(butterflySummary([first, second, first]), '块大小 8 · 3 级 / 块大小 8 · 2 级')
})

test('matrix leaves frozen layers empty and keeps shared modulation separate from regular layers', () => {
  const plan: LayerReport = {
    names: ['q', 'ffn'],
    depth: 42,
    next_step: 5,
    method: 'lora',
    up_lr_ratio: 3,
    ranges: [group(1, [10, 41], 'q'), group(2, [40, 41], 'ffn'), group(0, [], 'shared_block_modulation')],
  }
  const result = layerMatrix(plan)
  assert.equal(result.count, 3)
  assert.equal(result.rows[0].cells.length, 42)
  assert.equal(result.rows[0].cells[10].group?.index, 1)
  assert.equal(result.rows[1].cells[10].projection, undefined)
  assert.equal(result.rows[1].cells[41].group?.index, 2)
  assert.equal(result.rows.flatMap((r) => r.cells).filter((c) => c.group).length, 4)
})

test('matrix preserves the selected LoKr factor for each projection', () => {
  const item = group(1, [0, 1], 'q')
  item.projections = [
    { name: 'q', trainable: 2048, factor: 8 },
    { name: 'v', trainable: 512, factor: 4 },
  ]
  const result = layerMatrix({
    names: ['q', 'v', 'k'],
    depth: 2,
    next_step: 1,
    method: 'lokr',
    up_lr_ratio: 1,
    ranges: [item],
  })
  assert.deepEqual(
    result.rows.map((r) => r.cells[1].projection?.factor),
    [8, 4, undefined],
  )
})
