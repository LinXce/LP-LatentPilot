import test from 'node:test'
import assert from 'node:assert/strict'
import { example, offline } from '../src/flow/graph.ts'
import { effectiveParameters, filterParameters } from '../src/flow/effectiveParameters.ts'
import { placementEstimate, type Check } from '../src/flow/checkReport.ts'
import { bytes, errorMessage } from '../src/format.ts'

const specs = offline.capabilities.nodes
function sample(): Check {
  return {
    id: 'checked',
    scope: 'train',
    state: 'ready',
    effective: {
      training: { max_steps: 20, max_epochs: 0, batch_size: 2 },
      data: { caption_format: 'text' },
      sample: { prompts: ['Blue', '星空'] },
    },
    sources: {
      'training.batch_size': 'train',
      'training.max_steps': 'train',
      'training.max_epochs': 'default',
      'data.caption_format': 'default',
      'sample.prompts': 'service',
      ignored: 'train',
      'data.subsets.0': 'train',
    },
  }
}

test('automatic checkpoints appear once with the planned choice and both native search keys', () => {
  const report = sample()
  report.effective = { training: { gradient_checkpointing: true }, runtime: { auto_checkpoint: true } }
  report.sources = { 'training.gradient_checkpointing': 'default', 'runtime.auto_checkpoint': 'runtime' }
  report.estimates = {
    schedule: {
      checkpoint: 'adaptive',
      policy: 'speed',
      automatic: true,
      depth: 42,
      manual_blocks: 36,
      dynamic_offload: true,
      margin_bytes: 0,
      auto_checkpoint: true,
      checkpoint_eager: true,
    },
  } as Check['estimates']
  const rows = effectiveParameters(report, example(), specs)
  assert.equal(rows.length, 1)
  assert.equal(rows[0].text, '自动 · 预计免重算')
  for (const key of Object.keys(report.sources)) assert.equal(filterParameters(rows, key).length, 1)
  assert.equal(rows[0].src, 'runtime')
})

test('effective fields keep source order, active duration, exact defaults and legacy search terms', () => {
  const report = sample()
  const rows = effectiveParameters(report, example(), specs)
  assert.deepEqual(
    rows.map((r) => r.key),
    ['training.batch_size', 'training.max_steps', 'data.caption_format', 'sample.prompts'],
  )
  assert.equal(rows[0].name, specs.train.title)
  assert.equal(rows.at(-1)?.name, '本机服务')
  assert.equal(rows.at(-1)?.text, '["Blue","星空"]')
  assert.equal(filterParameters(rows, ''), rows)
  assert.deepEqual(filterParameters(rows, '引擎默认'), [rows[2]])
  assert.deepEqual(filterParameters(rows, '字幕'), [rows[2]])
  assert.deepEqual(filterParameters(rows, 'bLue'), [rows[3]])
  assert.deepEqual(filterParameters(rows, 'BATCH_SIZE'), [rows[0]])
  report.effective!.training.max_epochs = 5
  const updated = effectiveParameters(report, undefined, specs)
  assert.equal(updated[0].name, 'train')
  assert.equal(updated[1].key, 'training.max_epochs')
  assert.deepEqual(effectiveParameters(undefined, undefined, specs), [])
})

test('live placement replaces all related sizes together and old reports keep their budget estimate', () => {
  const estimates = {
    trainable: 32,
    estimated_device_bytes: 900,
    reserve_bytes: 300,
    resident_model_bytes: 600,
    offloaded_blocks: 2,
  }
  const schedule = {
    checkpoint: 'adaptive',
    policy: 'balanced',
    depth: 12,
    automatic: true,
    manual_blocks: 1,
    margin_bytes: 20,
    dynamic_offload: true,
    planned_bytes: 600,
    planned_blocks: 7,
  } as const
  const old = { need: 900, blocks: 2, resident: 600, live: false }
  const projected = { need: 600, blocks: 7, resident: 300, live: false }
  assert.deepEqual(placementEstimate(estimates), old)
  assert.deepEqual(placementEstimate({ ...estimates, schedule }), projected)
  assert.deepEqual(
    placementEstimate({ ...estimates, schedule: { ...schedule, pipeline_planned_bytes: 780 } }),
    { ...projected, need: 780 },
  )
  assert.deepEqual(
    placementEstimate({
      ...estimates,
      schedule: { ...schedule, checkpoint_eager: true, eager_planned_bytes: 830 },
    }),
    { ...projected, need: 830 },
  )
  assert.deepEqual(placementEstimate({ ...estimates, schedule: { ...schedule, available_bytes: 0 } }), {
    ...projected,
    live: true,
  })
  assert.equal(placementEstimate(undefined).need, undefined)
})

test('low-memory placement reports its controlling field and effective count without editing the report', () => {
  const report = sample()
  report.effective!.runtime = {
    low_vram: true,
    offload_blocks: 4,
    train_reserve_gib: 3,
    activation_offload: true,
  }
  report.sources = {
    'runtime.offload_blocks': 'default',
    'runtime.train_reserve_gib': 'service',
    'runtime.activation_offload': 'default',
    'runtime.low_vram': 'resource',
  }
  const before = structuredClone(report)
  const rows = effectiveParameters(report, example(), specs)
  assert.deepEqual(
    rows.slice(0, 3).map((r) => r.text),
    ['全部', '不使用', 'true'],
  )
  for (const row of rows.slice(0, 3)) {
    assert.equal(row.field, 'runtime.low_vram')
    assert.equal(row.src, 'resource')
    assert.equal(row.name, '极低显存模式')
  }
  assert.deepEqual(filterParameters(rows, '引擎默认'), [])
  assert.deepEqual(report, before)
  report.estimates = { trainable: 0, offloaded_blocks: 0 }
  assert.equal(effectiveParameters(report, undefined, specs)[0].text, '0')
})

test('formatting keeps binary thresholds, precision, and service errors intact', () => {
  assert.equal(bytes(1023), '1,023 B')
  assert.equal(bytes(1024), '1 KiB')
  assert.equal(bytes(1.25 * 1024 ** 3), '1.25 GiB')
  assert.equal(bytes(1024 ** 5), '1,024 TiB')
  assert.equal(errorMessage(new Error('读取失败')), '读取失败')
  assert.equal(errorMessage('草稿已保留'), '草稿已保留')
  assert.equal(errorMessage(0), '0')
})
