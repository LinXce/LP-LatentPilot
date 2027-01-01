import test from 'node:test'
import assert from 'node:assert/strict'
import { predict, type Forecast } from '../src/flow/forecast.ts'
const cfg: Forecast = {
  timestamp: 1000,
  counts: { remaining: 300, weights: 4, states: 2, images: 1, validation: 0 },
  space: { weights_bytes: 10, states_bytes: 10, images_bytes: 10, total_bytes: 30 },
  timing: { setup: 50, save: 10, sample: null, validation: null, ram_mib: 4000, reserved_mib: 9000 },
}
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
