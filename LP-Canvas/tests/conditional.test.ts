import { test } from 'node:test'
import assert from 'node:assert/strict'
import { enabled, updateMode } from '../src/flow/conditional.ts'
for (const [mode, from, to, dep, value] of [
  ['training.max_epochs', 0, 3, 'training.max_steps', 35],
  ['training.schedule', 'cosine', 'constant', 'training.min_lr_ratio', 0.2],
  ['training.loss', 'huber', 'mae', 'training.huber_delta', 0.15],
  ['data.caption_format', 'fixed', 'text', 'data.fixed_caption', 'keep me'],
  ['lokr.rank', 4, 0, 'lokr.alpha', 4],
] as const) {
  test('restore explicit override for ' + mode, () => {
    const a = updateMode({ [mode]: from, [dep]: value }, {}, mode, to)
    assert.equal(enabled(dep, a.params), false)
    assert.equal(a.params[dep], undefined)
    assert.equal(a.inactive[dep], value)
    const b = updateMode(a.params, a.inactive, mode, from)
    assert.equal(b.params[dep], value)
    assert.equal(enabled(dep, b.params), true)
  })
}
