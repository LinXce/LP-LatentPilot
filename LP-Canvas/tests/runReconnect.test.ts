import assert from 'node:assert/strict'
import { setImmediate as tick } from 'node:timers/promises'
import test from 'node:test'
import { connecting, online, reconnect, roots, snapshot } from '../src/client.ts'
import { api, ApiError, pinSession, resetSession } from '../src/http.ts'
import { reviewShutdown } from '../src/run/shutdown.ts'
import { observe } from '../src/run/monitor.ts'
import { logs, lost, panel, target } from '../src/run/state.ts'

test('a background reconnect cannot move a confirmed delete or shutdown to another service', async (t) => {
  let current = 'first'
  const writes: [string, string | null][] = []
  resetSession()
  t.after(resetSession)
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    const path = new URL(url, 'http://localhost').pathname.slice('/api/v1'.length)
    if (path === '/session') return Response.json({ api: 1, token: current })
    const auth = new Headers(init.headers).get('X-LP-Session')
    if (init.method === 'POST') writes.push([path, auth])
    if (auth !== current) return Response.json({ error: { message: 'session expired' } }, { status: 403 })
    if (path === '/runs') return Response.json({ runs: [], active: 0, paused: false, total: 0 })
    return Response.json({ instance: current })
  })
  const reviewed = await reviewShutdown()
  const request = await pinSession()
  await request('/runs/history/preview-delete', { ids: ['id'] })
  current = 'second'
  // A normal poll refreshes the shared session when the service restarts.
  assert.deepEqual(await api('/capabilities'), { instance: 'second' })
  const expired = (e: unknown) => e instanceof ApiError && e.status === 403
  await assert.rejects(() => request('/runs/history/delete', { confirm: 'digest' }), expired)
  await assert.rejects(reviewed.stop, expired)
  assert.deepEqual(writes, [
    ['/runs/history/preview-delete', 'first'],
    ['/runs/history/delete', 'first'],
    ['/service/shutdown', 'first'],
  ])
})

test('a service restart during catalog discovery cannot mix tables and roots from two services', async (t) => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'location')
  const original = snapshot.value
  const originalRoots = roots.value
  const initial = online.value
  Object.defineProperty(globalThis, 'location', { value: { protocol: 'http:' }, configurable: true })
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'location', previous)
    else Reflect.deleteProperty(globalThis, 'location')
    resetSession()
    online.value = initial
    snapshot.value = original
    roots.value = originalRoots
  })
  let instance = 'first'
  let sessions = 0
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    const path = new URL(url, 'http://localhost').pathname.slice('/api/v1'.length)
    if (path === '/session') {
      sessions++
      return Response.json({ api: 1, token: instance })
    }
    const token = new Headers(init.headers).get('X-LP-Session')
    if (token !== instance) return Response.json({ error: { message: 'expired' } }, { status: 403 })
    if (path === '/capabilities') {
      instance = 'second'
      return Response.json(original.capabilities)
    }
    if (path === '/resources') return Response.json({ roots: [{ id: 'second' }] })
    return assert.fail('unexpected request ' + path)
  })
  await reconnect()
  assert.equal(sessions, 1)
  assert.equal(online.value, false)
  assert.equal(roots.value, originalRoots)
  assert.equal(snapshot.value, original)
  await reconnect()
  assert.equal(online.value, true)
  assert.equal(roots.value[0].id, 'second')
})

test('a reconnect started on A cannot restart B or erase its first event', async (t) => {
  const original = snapshot.value
  const streams: Stream[] = []
  class Stream extends EventTarget {
    closed = false
    onerror!: () => void
    onmessage!: (e: MessageEvent) => void
    constructor() {
      super()
      streams.push(this)
    }
    close() {
      this.closed = true
    }
  }
  let retry!: () => Promise<void>
  let release!: (capabilities: Response) => void
  const capabilityRead = new Promise<Response>((resolve) => {
    release = resolve
  })
  let requests = 0
  const globals = {
    EventSource: Stream,
    location: { protocol: 'http:' },
    window: {
      clearTimeout() {},
      setTimeout(run: typeof retry) {
        retry = run
        return 1
      },
    },
  }
  for (const [key, value] of Object.entries(globals)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, key)
    Object.defineProperty(globalThis, key, { value, configurable: true })
    t.after(() => {
      if (previous) Object.defineProperty(globalThis, key, previous)
      else Reflect.deleteProperty(globalThis, key)
    })
  }
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const { pathname, searchParams } = new URL(url, 'http://localhost')
    const path = pathname.slice('/api/v1'.length)
    if (path === '/session') return Response.json({ api: 1, token: 'test' })
    if (path === '/capabilities') return ++requests === 1 ? capabilityRead : Response.error()
    if (path === '/resources') return Response.json({ roots: [] })
    if (path === '/catalog')
      return Response.json(
        original.catalogs[searchParams.get('base_model') + '/' + searchParams.get('adapter')],
      )
    const row = (id: string) => ({ id, status: 'running', seq: 0 })
    if (path === '/runs')
      return Response.json({ runs: [row('A'), row('B')], active: 2, paused: false, total: 2 })
    if (path.endsWith('/events')) return Response.json({ events: [], seq: 0 })
    return Response.json(row(path.split('/').at(-1)!))
  })
  try {
    online.value = panel.value = true
    await observe('A')
    streams[0].onerror()
    assert.ok(lost.value)
    const inflight = retry()
    await tick()
    assert.ok(connecting.value)
    assert.equal(requests, 1)
    await observe('B')
    const b = streams[1]
    b.onmessage(
      new MessageEvent('message', {
        data: JSON.stringify([{ seq: 1, event: 'progress', step: 1, time: 100 }]),
      }),
    )
    release(Response.json(original.capabilities))
    await inflight
    assert.equal(streams.length, 2)
    assert.equal(b.closed, false)
    assert.equal(target.value?.id, 'B')
    assert.equal(target.value?.seq, 1)
    assert.equal(logs.value.length, 1)
    assert.equal(lost.value, false)
    // A genuine connection failure must continue to schedule retries.
    b.onerror()
    const attempt = retry
    await attempt()
    assert.equal(online.value, false)
    assert.notEqual(retry, attempt)
  } finally {
    panel.value = false
    await observe('')
    resetSession()
    snapshot.value = original
    online.value = lost.value = false
  }
})
