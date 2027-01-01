import assert from 'node:assert/strict'
import test from 'node:test'
import { readUpdate } from '../src/ui/updateState'

const current = { trainer: '0.5.0', canvas: '0.3.0', revision: 1 }
const ready = {
  state: 'ready',
  current,
  release: { ...current, revision: 2 },
  token: 'f'.repeat(64),
  bytes: 2438123,
  dependencies: true,
  notes: '需要更换训练依赖。',
}

test('software update messages only accept a newer reviewed release with a full token', () => {
  assert.deepEqual(readUpdate(JSON.stringify(ready)), ready)
  for (const bad of [
    { release: current },
    { current: { ...current, revision: -1 } },
    { release: { ...ready.release, canvas: 'unknown' } },
    { bytes: 64 * 1024 * 1024 + 1 },
    { token: ready.token.slice(1) },
    { token: 'x'.repeat(64) },
    { dependencies: 'false' },
    { state: 'restart' },
  ]) {
    assert.equal(readUpdate(JSON.stringify({ ...ready, ...bad })), undefined)
  }
})

test('invalid, cancelled and progress messages cannot become update requests', () => {
  assert.equal(readUpdate('{'), undefined)
  assert.equal(readUpdate(' '.repeat(16385) + JSON.stringify(ready)), undefined)
  assert.deepEqual(readUpdate(JSON.stringify({ ...ready, state: 'cancelled' })), { state: 'cancelled' })
  const message = 'x'.repeat(570)
  assert.deepEqual(readUpdate(JSON.stringify({ ...ready, state: 'progress', message })), {
    state: 'progress',
    message: message.slice(0, 500),
  })
})
