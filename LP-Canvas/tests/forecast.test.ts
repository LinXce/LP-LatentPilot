import test from 'node:test'
import assert from 'node:assert/strict'
import { predict, type Forecast } from '../src/flow/forecast.ts'
import { highestMemory, stageMemory, updateAlerts } from '../src/run/memory.ts'
const cfg: Forecast = {
  timestamp: 1000,
  counts: { remaining: 300, weights: 4, states: 2, images: 1, validation: 0 },
  space: { weights_bytes: 10, states_bytes: 10, images_bytes: 10, total_bytes: 30 },
  timing: { setup: 50, save: 10, sample: null, validation: null, ram_mib: 4000, reserved_mib: 9000 },
}
test('stage memory never invents cache or sample peaks, and updates avoid single-step alarms', () => {
  assert.deepEqual(stageMemory({ peak_reserved_mib: 3000 }), [])
  assert.deepEqual(
    stageMemory({
      phase_latents_allocated_mib: 300,
      phase_latents_reserved_mib: 500,
      phase_sample_allocated_mib: 300,
      phase_sample_reserved_mib: 100,
    }),
    [{ key: 'latents', label: '图像编码', allocated: 300, reserved: 500 }],
  )
  assert.deepEqual(
    stageMemory(undefined, { train: 1300, sample: NaN, unknown: 2000 }).map((x) => x.key),
    ['train'],
  )
  assert.deepEqual(updateAlerts({ zero_grad_streak: 2, unchanged_streak: 1 }), [])
  assert.equal(updateAlerts({ zero_grad_streak: 3, unchanged_streak: 4 }).length, 2)
})
test('highest observed stage includes separate encoders, ties and no-data history', () => {
  assert.equal(highestMemory(stageMemory({ peak_reserved_mib: 1890 })), undefined)
  const stats = {
    phase_text_allocated_mib: 11300,
    phase_text_reserved_mib: 12042,
    phase_train_allocated_mib: 1210,
    phase_train_reserved_mib: 1890,
  }
  assert.deepEqual(highestMemory(stageMemory(stats)), { reserved: 12042, labels: ['文本编码'] })
  assert.deepEqual(highestMemory(stageMemory(undefined, { train: 1890, sample: 1890, save: 1500 })), {
    reserved: 1890,
    labels: ['参数更新', '采样'],
  })
})
test('no invented speed without matching records and no charge for completed steps', () => {
  assert.equal(predict(cfg).seconds, undefined)
  assert.equal(predict(cfg, 1).seconds, 360)
  assert.equal(predict(cfg, 0).seconds, undefined)
  assert.deepEqual(predict(cfg, 1).missing, ['采样'])
})
test('historical speeds include separate overhead and a range, manual estimates remain local', () => {
  const v: Forecast = { ...cfg, rate: 2, rate_min: 1, rate_max: 3, source: 'history', observations: 4 }
  assert.equal(predict(v).seconds, 210)
  assert.equal(predict(v).slowest, 360)
  assert.equal(predict(v).fastest, 160)
  assert.equal(predict(v, 4).seconds, 135)
  assert.equal(predict(v, 4).slowest, undefined)
  assert.equal(v.rate, 2)
})
