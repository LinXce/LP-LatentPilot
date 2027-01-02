import assert from 'node:assert/strict'
import test from 'node:test'
import { readUpdate, updateNotes } from '../src/ui/updateState'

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

test('GitHub metadata can only offer a newer update for a separate download', () => {
  const offer = {
    state: 'online',
    current,
    revision: 2,
    token: ready.token,
    trainer: '0.6.58',
    bytes: 1234,
  }
  assert.deepEqual(readUpdate(JSON.stringify(offer)), offer)
  for (const invalid of [
    { bytes: 0 },
    { bytes: 67108865 },
    { trainer: 'unknown' },
    { revision: 1 },
    { token: 'https://example.com/file' },
    { state: 'ready' },
  ])
    assert.equal(readUpdate(JSON.stringify({ ...offer, ...invalid })), undefined)
})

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
    { notes_en: ['no'] },
    { notes_en: 'x'.repeat(1201) },
    { message_en: true },
    { state: 'restart' },
  ]) {
    assert.equal(readUpdate(JSON.stringify({ ...ready, ...bad })), undefined)
  }
})

test('language changes keep release notes and progress paired without touching user data', () => {
  const both = { ...ready, notes_en: 'Updated · D:/中文 {0}' }
  assert.deepEqual(readUpdate(JSON.stringify(both)), both)
  assert.equal(updateNotes(both, true), both.notes_en)
  assert.equal(updateNotes(both, false), ready.notes)
  assert.equal(updateNotes(ready, true), ready.notes)
  assert.equal(updateNotes({ ...both, notes: '' }, false), both.notes_en)
  const progress = { state: 'progress', message: '核对更新文件', message_en: 'Verifying files' }
  assert.deepEqual(readUpdate(JSON.stringify(progress)), progress)
  assert.equal(readUpdate(JSON.stringify({ ...progress, message_en: false })), undefined)
  const emoji = { ...ready, notes: '🚀'.repeat(1200) }
  assert.deepEqual(readUpdate(JSON.stringify(emoji)), emoji)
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
