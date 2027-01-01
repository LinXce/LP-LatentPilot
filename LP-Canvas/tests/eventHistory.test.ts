import assert from 'node:assert/strict'
import { setImmediate as tick } from 'node:timers/promises'
import test from 'node:test'
import { effectScope, ref } from 'vue'
import { resetSession } from '../src/http.ts'
import { logs, target, clearObservation } from '../src/run/state.ts'
import { useEventHistory } from '../src/run/eventHistory.ts'
import type { Run, EventRow } from '../src/run/protocol.ts'

test('live markers merge with bounded historical gaps, retry and ignore obsolete requests', async (t) => {
  const scope = effectScope()
  const saved = Object.getOwnPropertyDescriptor(globalThis, 'document')
  Object.defineProperty(globalThis, 'document', { configurable: true, value: { hidden: false } })
  t.after(() => {
    scope.stop()
    clearObservation()
    resetSession()
    if (saved) Object.defineProperty(globalThis, 'document', saved)
    else Reflect.deleteProperty(globalThis, 'document')
  })
  const event = (seq: number, step = seq) => ({ event: 'export', seq, step, time: 10 }) as EventRow
  const calls: string[] = []
  let release!: (v: Response) => void
  let fail = false
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    if (url.includes('/session')) return Response.json({ token: 'mock', api: 1 })
    const query = new URL(url, 'http://localhost').searchParams
    calls.push(query.get('after') + '-' + query.get('before'))
    if (fail) return Response.error()
    if (query.get('before') === '301') return new Promise<Response>((r) => (release = r))
    return Response.json({ events: [event(Number(query.get('after')) + 1)] })
  })
  const key = ref('a'),
    enabled = ref(true)
  target.value = { id: 'a' } as Run
  logs.value = [event(3)]
  const h = scope.run(() =>
    useEventHistory(
      () => key.value,
      () => enabled.value,
    ),
  )!
  const ids = () => h.events.value.map((e) => e.seq)
  await tick()
  assert.deepEqual(ids(), [1, 3])
  logs.value = [event(3), event(4)]
  await tick()
  assert.deepEqual(ids(), [1, 3, 4])
  assert.deepEqual(calls, ['0-3'])
  logs.value = [event(9), event(10)]
  await tick()
  assert.deepEqual(ids(), [1, 3, 4, 5, 9, 10])
  assert.deepEqual(calls, ['0-3', '4-9'])
  logs.value = [event(301)]
  await tick()
  assert.ok(h.loading.value)
  key.value = 'b'
  target.value = { id: 'b' } as Run
  logs.value = [event(1)]
  await tick()
  release(Response.json({ events: [event(299)] }))
  await tick()
  assert.deepEqual(ids(), [1])
  assert.ok(!h.loading.value)
  fail = true
  logs.value = [event(5)]
  await tick()
  assert.equal(h.failed.value, true)
  fail = false
  h.retry()
  await tick()
  assert.deepEqual(ids(), [1, 5])
  assert.equal(h.failed.value, false)
  const requests = calls.length
  enabled.value = false
  logs.value = [event(10)]
  await tick()
  assert.deepEqual(ids(), [10])
  assert.equal(calls.length, requests)
  scope.stop()
  logs.value = [event(11)]
  await tick()
  assert.deepEqual(ids(), [10])
})
