import assert from 'node:assert/strict'
import test from 'node:test'
import { recentUpdates, scheduleChanges, timingStats } from '../src/run/analysis.ts'
import { applyEvents, type EventRow, type Progress, type Run } from '../src/run/protocol.ts'

function update(step: number, seconds: number, examples?: number) {
  return { step, update_seconds: seconds, examples, it_per_sec: 100 } as Progress
}

test('analyzer uses real update durations and examples after the resumed warm-up, including the tail', () => {
  const result = recentUpdates(
    [
      update(40, 10, 1),
      update(41, 32, 2),
      update(42, 2, 2),
      update(43, 1, 1),
      update(44, 3, 2),
      update(45, 4, 2),
    ],
    40,
  )!
  assert.deepEqual([result.start, result.end, result.median, result.p90, result.peak], [42, 45, 2.5, 4, 4])
  assert.equal(result.speed, 4 / 10)
  assert.equal(result.throughput, 7 / 10)
  assert.deepEqual(result.groups, [
    { size: 1, count: 1, duration: 1 },
    { size: 2, count: 3, duration: 9 },
  ])
  assert.equal(recentUpdates([update(41, 2, 1)], 40)?.speed, 0.5)
})

test('old metrics do not invent throughput or plot invalid timings, and the window is bounded', () => {
  assert.equal(recentUpdates([update(1, 0), update(2, NaN), update(3, Infinity)], 0), undefined)
  const result = recentUpdates(
    Array.from({ length: 200 }, (_, i) => update(i + 1, 0.5)),
    0,
  )!
  assert.deepEqual([result.start, result.end, result.rows.length], [73, 200, 128])
  assert.equal(result.throughput, undefined)
  assert.deepEqual(result.groups, [])
  assert.equal(recentUpdates([update(1, 1, 0.5)], 0)?.throughput, undefined)
})

test('stream and reconnect keep only the latest profile and bounded scheduling history', () => {
  const events: EventRow[] = []
  for (let i = 1; i <= 10; i++) {
    events.push({ seq: events.length + 1, time: 0, event: 'residency', message: 'move ' + i })
    events.push({ seq: events.length + 1, time: 0, event: 'activation_policy', message: 'keep ' + i })
    events.push({
      seq: events.length + 1,
      time: 0,
      event: 'kernel_profile',
      updates: i,
      clock: 'cuda',
      mean_ms: { forward: 2, backward: -1, extra: 3 },
    } as EventRow)
  }
  const run = applyEvents({ seq: 0 } as Run, events, [])!.run
  assert.equal(run.performance?.length, 17)
  assert.equal(scheduleChanges(run).length, 8)
  assert.equal(scheduleChanges(run)[0].message, 'keep 10')
  assert.deepEqual(timingStats(run), { profile_updates: 10, profile_cuda: 1, profile_forward_ms: 2 })
  const replay = applyEvents(run, events, [])!.run
  assert.deepEqual(replay.performance, run.performance)
  const finalized: Run = {
    ...run,
    result: {
      metrics: { profile_truncated: 1 },
      integrity: 'ok',
      status: 'succeeded',
      issues: [],
      warnings: [],
      artifacts_checked: true,
      checkpoints: [],
      samples: [],
      exports: [],
      step: 10,
    },
  }
  assert.deepEqual(timingStats(finalized), { profile_truncated: 1 })
  assert.equal(timingStats({} as Run), undefined)
  assert.equal(
    timingStats({
      performance: [{ event: 'kernel_profile', seq: 1, updates: 4, clock: 'unknown' }],
    } as Run),
    undefined,
  )
})
