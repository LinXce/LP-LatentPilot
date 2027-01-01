import test from 'node:test'
import assert from 'node:assert/strict'
import { applyEvents, speed, type EventRow, type Run } from '../src/run/protocol.ts'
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
