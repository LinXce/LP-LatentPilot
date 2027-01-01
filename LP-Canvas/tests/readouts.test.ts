import test from 'node:test'
import assert from 'node:assert/strict'
import { eventText } from '../src/run/logs.ts'
import { duration, speed, type Run, type EventRow } from '../src/run/protocol.ts'
import { readouts, remainingSeconds } from '../src/run/readouts.ts'

function run() {
  return {
    status: 'running',
    stage: 'train',
    start_step: 240,
    progress: {
      step: 249,
      total_steps: 2600,
      epoch: 5,
      total_epochs: 50,
      time: 100,
      loss: 0.77550697,
      average_loss: 0.67388787,
      lr: 0.0001,
      validation_loss: 0.251,
      it_per_sec: 0.58880738,
      total_update_seconds: 20,
      elapsed_seconds: 25,
      eta_seconds: 4000,
    },
  } as Run
}

test('slow updates use the exact same it/s scale on the card and in the log', () => {
  const r = run()
  const row = { ...r.progress, seq: 2, event: 'progress' } as EventRow
  const f = readouts(r, 101)
  assert.equal(speed(f.currentSpeed), '0.59 it/s')
  assert.ok(eventText(row).endsWith('0.59 it/s'))
  assert.equal(f.averageSpeed, '0.45 it/s')
  assert.equal(f.currentLoss, 0.77550697)
  assert.equal(f.averageLoss, 0.67388787)
  assert.equal(speed(0.005), '<0.01 it/s')
  assert.equal(speed(NaN), '—')
})

test('elapsed advances independently, projected total is anchored at the last update', () => {
  const r = run()
  const f = readouts(r, 101)
  assert.equal(f.elapsed, 26)
  assert.equal(f.estimated, 4025)
  assert.equal(readouts(r, 103).estimated, 4025)
  r.live = { step: 249, stop_step: 259 } as Run['live']
  assert.equal(remainingSeconds(r), 10 / r.progress!.it_per_sec)
  assert.equal(readouts(r, 103).estimated, 25 + 10 / r.progress!.it_per_sec)
  r.live!.paused = true
  assert.equal(readouts(r, 104).estimated, undefined)
  r.live!.paused = false
  r.activity = { event: 'validating', step: 249, completed: 1, total: 2 }
  assert.equal(remainingSeconds(r), undefined)
  r.live!.step = 250
  const next = readouts(r, 104)
  assert.equal(next.currentSpeed, undefined)
  assert.equal(next.averageLoss, undefined)
  assert.equal(next.estimated, undefined)
})

test('completed runs distinguish final and mean values and exclude setup from mean speed', () => {
  const r = run()
  r.status = 'succeeded'
  r.start_step = 0
  Object.assign(r.progress!, { step: 2600, it_per_sec: 1.16932061 })
  r.result = {
    status: 'completed',
    integrity: 'ok',
    artifacts_checked: true,
    step: 2600,
    issues: [],
    warnings: [],
    checkpoints: [],
    exports: [],
    samples: [],
    metrics: { updated: 2600, update_seconds: 2342.4985, seconds: 2383.703, average_loss: 0.67388787 },
  }
  const f = readouts(r, 100000)
  assert.equal(f.averageSpeed, '1.11 it/s')
  assert.equal(speed(f.currentSpeed), '1.17 it/s')
  assert.equal(duration(f.elapsed), '39分 44秒')
  assert.equal(duration(f.updateSeconds), '39分 2秒')
  assert.equal(f.currentLoss?.toPrecision(5), '0.77551')
  assert.equal(f.averageLoss?.toPrecision(5), '0.67389')
  assert.equal(f.estimated, undefined)
})

test('reconnect uses training setup time and never treats a partial history as a whole run', () => {
  const r = run()
  delete r.progress!.time
  delete r.progress!.elapsed_seconds
  delete r.progress!.total_update_seconds
  delete r.progress!.average_loss
  r.performance = [{ seq: 2, event: 'training', time: 85, setup_seconds: 10 }]
  const f = readouts(r, 100)
  assert.equal(f.elapsed, 25)
  assert.equal(f.averageSpeed, undefined)
  assert.equal(f.averageLoss, undefined)
  r.progress!.average_loss = 0
  assert.equal(readouts(r, 101).averageLoss, 0)
  r.status = 'queued'
  assert.equal(readouts(r, 101).elapsed, undefined)
})

test('cache backoff in the event log is tied to the rejected tier', () => {
  const e = { event: 'activation_policy', seq: 18, time: 1, message: '缩减', retry_after_steps: 64 }
  assert.match(eventText(e), /至少等待 64 步/)
})
