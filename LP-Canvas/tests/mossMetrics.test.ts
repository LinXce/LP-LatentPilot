import assert from 'node:assert/strict'
import test from 'node:test'
import { metricEvidence, metricLabels, series } from '../src/run/curves.ts'
import type { Progress } from '../src/run/protocol.ts'

test('only measured MOSS optional curves appear, including sparse historical diagnostics and zero values', () => {
  const points = Array.from({ length: 3000 }, (_, i) => ({ step: i + 1, loss: 0.2 }) as Progress)
  assert.deepEqual(metricEvidence(points), [])
  assert.equal(metricLabels(undefined, points).moss_loss_q4, undefined)
  Object.assign(points[2], {
    moss_loss_q1: 0.1,
    moss_count_q1: 3,
    moss_residual_channel: 11,
    moss_loss_q4: 0.3,
    moss_residual_peak: 201,
    moss_residual_layer: 0,
  })
  Object.assign(points[1100], { moss_residual_peak: 190, moss_residual_layer: 37 })
  Object.assign(points[2600], { moss_loss_q1: 0, moss_clean_share: 0.25 })
  const prior = metricEvidence(points.slice(0, 2000))
  const recent = points.slice(2000)
  const menu = metricLabels(undefined, recent, prior)
  assert.equal(prior.length, 2)
  assert.equal(prior.at(-1)?.moss_residual_layer, 37)
  assert.ok(menu.moss_loss_q1 && menu.moss_loss_q4 && menu.moss_residual_peak && menu.moss_clean_share)
  assert.deepEqual(series(points, 'moss_residual_peak')[0], { step: 3, value: 201, layer: 0, channel: 11 })
  assert.equal(menu.moss_loss_q2, undefined)
  assert.equal(menu.moss_loss_q3, undefined)
  assert.deepEqual(series(points, 'moss_loss_q1'), [
    { step: 3, value: 0.1, count: 3 },
    { step: 2601, value: 0 },
  ])
})
