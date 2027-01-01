import test from 'node:test'
import assert from 'node:assert/strict'
import { memorySummary } from '../src/run/logs.ts'
import {
  applyEvents,
  currentStep,
  percent,
  stageText,
  speed,
  updateRate,
  type EventRow,
  type Run,
} from '../src/run/protocol.ts'
test('sample iterations, gaps, duplicates and old events do not change optimizer counters', () => {
  const row = { seq: 7, progress: { step: 3 } } as Run
  const events = [
    { seq: 6, event: 'progress', step: 2 },
    { seq: 8, event: 'progress', step: 4, epoch: 1 },
    { seq: 8, event: 'progress', step: 4 },
    { seq: 9, event: 'sample_progress', iteration: 99, step: 12 },
  ] as EventRow[]
  const a = applyEvents(row, events, [])!
  assert.equal(a.points.length, 1)
  assert.equal(a.run.progress!.step, 4)
  assert.equal(a.run.progress!.epoch, 1)
  assert.equal(a.run.activity!.iteration, 99)
  assert.equal(applyEvents(row, [events.at(-1)!], []), undefined)
})
test('resumed meter starts at the checkpoint and cache counts end with their stage', () => {
  const run = {
    status: 'running',
    stage: 'cache-text',
    seq: 4,
    activity: { event: 'cache', items: 5, total: 5 },
    progress: null,
    start_step: 2,
    plan: { total_steps: 4 },
  } as Run
  assert.equal(currentStep(run), 2)
  assert.equal(percent(run), 50)
  assert.equal(stageText(run), '文本缓存 5 / 5')
  assert.equal(stageText({ ...run, stage: 'train' }), '训练')
  for (const event of ['status', 'stage']) {
    const next = applyEvents(run, [{ seq: 5, time: 0, event, stage: 'train' }], [])!.run
    assert.equal(next.activity, null)
    assert.equal(stageText(next), '训练')
    assert.equal(percent(next), 50)
    const after = applyEvents(next, [{ seq: 6, time: 0, event: 'progress', step: 3 }], [])!.run
    assert.equal(currentStep(after), 3)
    assert.equal(percent(after), 75)
  }
  assert.equal(percent({ ...run, plan: { total_steps: 0 } }), 0)
})
test('memory log separates optional activation estimates from actual prefetch', () => {
  const row = { seq: 1, time: 0 }
  assert.equal(memorySummary({ ...row, event: 'other' }), undefined)
  assert.equal(
    memorySummary({ ...row, event: 'lora_up_summary', fused_calls: 0, fallback_calls: 12 }),
    'LoRA 上投影 · 融合 0 次 · addmm 12 次（含重算）',
  )
  assert.equal(
    memorySummary({
      ...row,
      event: 'int8_kernels',
      vector_decode: true,
      convrot_projections: 252,
      convrot_impl: 'mma',
    }),
    'INT8 算子 · 向量反量化 · ConvRot Tensor Core 融合 252 个投影',
  )
  assert.equal(
    memorySummary({ ...row, event: 'lora_up', ranks: [16, 32], projections: 192 }),
    'LoRA 上投影融合 · 192 个候选投影 · Rank 16、32',
  )
  assert.equal(
    memorySummary({ ...row, event: 'lora_up_fallback', rank: 16, rows: 4269, columns: 6144 }),
    'LoRA 上投影沿用 addmm · 4269 × 6144 · Rank 16',
  )
  assert.equal(
    memorySummary({ ...row, event: 'norm_rope', head_width: 128 }),
    'Q/K 归一化与旋转融合 · 每头 128 维',
  )
  assert.equal(
    memorySummary({ ...row, event: 'memory_plan', selected_offload_blocks: 0, retention_bytes: 0 }),
    '显存计划 · 卸载 0 层 · 额外激活缓存 0.0 MiB',
  )
  assert.match(
    memorySummary({ ...row, event: 'acceleration', prefetched_blocks: 7, staging: true })!,
    /预取 7 层 · 双缓冲暂存/,
  )
})
test('mean speed uses only updates committed by this invocation, never the resumed step', () => {
  assert.equal(updateRate({ step: 249, updated: 9, seconds: 123, update_seconds: 20 }), '0.45 it/s')
  assert.equal(updateRate({ updated: 1, update_seconds: 750 }), '<0.01 it/s')
  assert.equal(updateRate({ step: 249, update_seconds: 20 }), undefined)
  for (const v of [NaN, 0, Infinity, -1]) {
    assert.equal(updateRate({ updated: 4, update_seconds: v }), undefined)
    assert.equal(updateRate({ updated: v, update_seconds: 4 }), undefined)
  }
})
test('high rate replay keeps bounded chart, missing speed stays unknown', () => {
  const n = 100000
  let run = { seq: 0, progress: null } as Run
  let values = applyEvents(run, [], [])!.points
  for (let s = 0; s < n; s += 200) {
    const data = applyEvents(
      run,
      Array.from({ length: 200 }, (_, i) => ({
        seq: s + i + 1,
        event: 'progress',
        step: s + i + 1,
        time: 1,
      })),
      values,
    )!
    values = data.points
    run = data.run
  }
  assert.equal(run.progress?.step, n)
  assert.equal(values.length, 1000)
  assert.equal(speed(0), '—')
  assert.equal(speed(0.25), '4.00 s/it')
})
