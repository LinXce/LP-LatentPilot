import test from 'node:test'
import assert from 'node:assert/strict'
import {
  activeCount,
  clearObservation,
  compactRun,
  editorVisible,
  executing,
  hasEventWindow,
  logs,
  panel,
  points,
  reachedEnd,
  receiveEvents,
  syncQueue,
  target,
  traces,
} from '../src/run/state.ts'
import { logPageSize, readStreamBatch, type Run } from '../src/run/protocol.ts'
import { metricWindowSize } from '../src/run/traces.ts'

const progress = (seq: number) => ({
  event: 'progress',
  time: seq,
  seq,
  step: seq,
  validation_loss: 1 / seq,
  gradient_layers: 2,
})

test('queue status and observation are usable without a browser or server', () => {
  const sample = {
    name: 'tiny',
    status: 'running',
    stage: 'train',
    start_step: 0,
    activity: null,
    plan: { total_steps: 20 },
    progress: null,
  } as const
  assert.equal(activeCount.value, 0)
  syncQueue(1, true, sample)
  assert.equal(compactRun.value, sample)
  assert.ok(executing.value)
  syncQueue(0, false)
  assert.equal(compactRun.value, undefined)
  assert.ok(reachedEnd.value)
  syncQueue(0, false)
  assert.ok(reachedEnd.value)
  panel.value = true
  syncQueue(0, false)
  assert.equal(reachedEnd.value, false)
  panel.value = false
})

test('queue controls load without an editor and only request detail for visible panels', async () => {
  const { detail, connected } = await import('../src/run/monitor.ts')
  assert.equal(connected.value, false)
  assert.equal(detail.value, false)
  try {
    panel.value = true
    assert.equal(detail.value, true)
    editorVisible.value = false
    assert.equal(detail.value, false)
  } finally {
    panel.value = false
    editorVisible.value = true
  }
})

test('broken stream frames are rejected as a unit while extension events survive', () => {
  const valid = [progress(1), { seq: 2, time: 2, event: 'future', payload: { custom: true } }]
  assert.deepEqual(readStreamBatch(JSON.stringify(valid)), valid)
  assert.deepEqual(readStreamBatch('[]'), [])
  for (const raw of ['[', '{}', 'null', '"ok"']) assert.equal(readStreamBatch(raw), undefined)
  for (const invalid of [
    null,
    {},
    { seq: 3 },
    { ...progress(3), seq: '3' },
    { ...progress(3), gradients: {} },
  ])
    assert.equal(readStreamBatch(JSON.stringify([...valid, invalid])), undefined)
})

test('an event gap leaves all windows untouched until a new snapshot arrives', () => {
  clearObservation()
  assert.equal(receiveEvents([progress(1)]), false)
  target.value = { seq: 0 } as Run
  assert.ok(receiveEvents([progress(1)]))
  const before = [target.value, logs.value, points.value, traces.value]
  assert.equal(receiveEvents([progress(2), progress(4)]), false)
  ;[target.value, logs.value, points.value, traces.value].forEach((current, i) =>
    assert.equal(current, before[i]),
  )
  assert.ok(receiveEvents([progress(1), progress(2)]))
  assert.deepEqual(
    logs.value.map((r) => r.seq),
    [1, 2],
  )
  assert.deepEqual(
    traces.value.validation.map((r) => r.seq),
    [1, 2],
  )
  clearObservation()
})

test('live traces, measurements and logs retain their respective windows across task switches', () => {
  target.value = { seq: 0 } as Run
  const count = 1103
  assert.ok(receiveEvents(Array.from({ length: count }, (_, i) => progress(i + 1))))
  assert.equal(logPageSize, 120)
  assert.equal(metricWindowSize, 1000)
  assert.equal(logs.value.length, logPageSize)
  assert.equal(logs.value[0].seq, count - logPageSize + 1)
  for (const series of [points.value, traces.value.validation, traces.value.gradients]) {
    assert.equal(series.length, metricWindowSize)
    assert.equal(series[0].seq, count - metricWindowSize + 1)
    assert.equal(series.at(-1)?.seq, count)
  }
  clearObservation()
  assert.equal(target.value, undefined)
  assert.deepEqual(traces.value, { validation: [], gradients: [] })
  assert.deepEqual(logs.value, [])
  assert.deepEqual(points.value, [])
})

test('replayed frames are idempotent and only the latest gradient detail stays resident', () => {
  clearObservation()
  target.value = { id: 'one', created: 15, seq: 0 } as Run
  const measured = (seq: number) => ({
    ...progress(seq),
    gradients: { layers: [{ layer: 4, grad: 0.2, weight: 1, change: 0.1 }], channels: [] },
    gradient_layers: undefined,
  })
  const first = measured(1)
  const last = measured(2)
  assert.ok(receiveEvents([first, first, last, last]))
  assert.deepEqual(
    logs.value.map((e) => e.seq),
    [1, 2],
  )
  assert.equal(traces.value.latest?.gradients, last.gradients)
  assert.equal(points.value[0], logs.value[0])
  for (const row of [...logs.value, ...points.value, ...traces.value.validation]) {
    assert.equal('gradients' in row, false)
    assert.equal('gradient_layers' in row && row.gradient_layers, 1)
  }
  assert.ok(first.gradients)
  const state = [target.value, logs.value, points.value, traces.value]
  assert.ok(receiveEvents([first, last]))
  assert.ok(receiveEvents([]))
  const after = [target.value, logs.value, points.value, traces.value]
  after.forEach((value, index) => assert.equal(value, state[index]))
  const report = { ...target.value, status: 'succeeded' as const }
  assert.ok(hasEventWindow(report))
  for (const changes of [{ id: 'other' }, { created: 16 }, { seq: 3 }, { progress: null }])
    assert.equal(hasEventWindow({ ...report, ...changes }), false)
  clearObservation()
  assert.equal(hasEventWindow(report), false)
})
