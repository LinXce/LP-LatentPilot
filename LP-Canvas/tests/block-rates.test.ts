import { strict as assert } from 'node:assert'
import test from 'node:test'
import { nextRange, rateIssue, rates, rateText } from '../src/flow/blockRates.ts'

test('learning-rate ranges use inclusive, disjoint indices and honor model depth', () => {
  const a = { start: 2, end: 4, ratio: 0.25 }
  const b = { start: 0, end: 1, ratio: 1.5 }
  assert.equal(rateIssue([a, b], 5), '')
  assert.equal(nextRange([a, b], 5), undefined)
  assert.deepEqual(nextRange([a], 5), { start: 0, end: 1, ratio: 1 })
  assert.deepEqual(nextRange([b], 5), { start: 2, end: 4, ratio: 1 })
  assert.match(rateIssue([a], 4), /0–3/)
  assert.match(rateIssue([a, { ...b, end: 2 }], 5), /第 2 层/)
  for (const bad of [
    null,
    {},
    '1-2',
    2.5,
    { ...a, start: 5 },
    { ...a, extra: 0 },
    { ...a, end: 3.4 },
    { ...a, ratio: NaN },
    { ...a, ratio: 0 },
  ]) {
    assert.ok(rateIssue([bad], 8))
  }
  assert.deepEqual(rates([a, a]), [])
  assert.equal(rateText([a, b]), '2–4 层 × 0.25 · 0–1 层 × 1.5')
})
