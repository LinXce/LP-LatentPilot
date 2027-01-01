import test from 'node:test'
import assert from 'node:assert/strict'
import { ref, nextTick } from 'vue'
import { createExitGate, cancelExitWait, exitStage } from '../src/exitGate.ts'
import {
  connectDesktop,
  showLightMonitor,
  maximized,
  frame,
  readClosePrompt,
  closeShown,
  decideClose,
  closePrompt,
  serviceClosing,
} from '../src/desktop.ts'
import { parkHistory, resumeHistory, forgetParkedHistory, type Session } from '../src/flow/trayHistory.ts'
import { example } from '../src/flow/graph.ts'
import { makePage, modified, decodePages, encodePages } from '../src/flow/pages.ts'

test('exit gate rechecks late writes, rejects stale messages and stops watching when canceled', async () => {
  const log: string[] = []
  const busy = ref(true)
  const gate = createExitGate(
    (m) => log.push(m),
    () => busy.value,
  )
  for (const id of ['0', '0001', '-3', '4294967296', '3:x']) gate.receive('check-exit:' + id)
  assert.equal(log.length, 0)
  gate.receive('check-exit:1')
  gate.receive('check-exit:1')
  assert.equal(exitStage.value, 'waiting')
  cancelExitWait()
  busy.value = false
  await nextTick()
  assert.deepEqual(log, ['close-wait:1', 'close-cancel:1'])
  gate.receive('check-exit:2')
  busy.value = true
  assert(!gate.defer('1'))
  assert(gate.defer('2'))
  gate.receive('dismiss-close:1')
  busy.value = false
  await nextTick()
  assert.deepEqual(log.slice(-3), ['close-check:2', 'close-wait:2', 'close-check:2'])
  assert.equal(exitStage.value, 'checking')
  gate.acknowledged('2')
  assert.equal(exitStage.value, undefined)
  busy.value = true
  gate.receive('check-exit:3')
  gate.receive('dismiss-close:3')
  busy.value = false
  await nextTick()
  assert.equal(log.at(-1), 'close-wait:3')
  gate.reset()
})

test('native requests commit the focused field, reject unknown messages and preserve unsaved edits', async (t) => {
  const events: string[] = []
  class Field {
    blur() {
      events.push('blur')
    }
  }
  const webview = Object.assign(new EventTarget(), {
    postMessage: (message: string) => events.push(message),
  })
  Object.assign(globalThis, {
    HTMLElement: Field,
    document: { activeElement: new Field(), documentElement: { dataset: { theme: 'dark' } } },
    window: { chrome: { webview } },
  })
  t.after(() => {
    for (const key of ['HTMLElement', 'document', 'window']) Reflect.deleteProperty(globalThis, key)
  })
  const send = async (data: unknown) => {
    webview.dispatchEvent(new MessageEvent('message', { data }))
    await Promise.resolve()
  }
  let saved = false
  const disconnect = connectDesktop(() => saved, showLightMonitor)
  await send({ data: 'close' })
  await send('service/shutdown')
  await send('save-exit:0')
  await send('save-exit:4294967296')
  await send('save-exit:15')
  await send('close')
  saved = true
  await send('save-exit:16')
  await send('close')
  await send('monitor')
  document.documentElement.dataset.theme = 'light'
  showLightMonitor()
  disconnect!()
  await send('close')
  assert.deepEqual(events, [
    'ready',
    'blur',
    'close-unsaved:15',
    'blur',
    'unsaved',
    'blur',
    'close-ready:16',
    'blur',
    'close-ready',
    'blur',
    'monitor-dark',
    'monitor-light',
  ])
})

test('window close confirmations reject stale and impossible queue counts and are single use', async (t) => {
  const out: string[] = []
  const webview = Object.assign(new EventTarget(), { postMessage: (data: string) => out.push(data) })
  Object.assign(globalThis, {
    window: { chrome: { webview } },
    document: { querySelector: () => null },
    HTMLElement: class {},
  })
  const off = connectDesktop(
    () => true,
    () => {},
    undefined,
    undefined,
    () => true,
  )
  t.after(() => {
    off?.()
    for (const k of ['window', 'document', 'HTMLElement']) Reflect.deleteProperty(globalThis, k)
  })
  const send = async (data: string) => {
    webview.dispatchEvent(new MessageEvent('message', { data }))
    await Promise.resolve()
  }
  for (const bad of [
    'confirm-close:1:1:0:active',
    'confirm-exit:1:0:0:active:',
    'confirm-exit:1:1:2:paused:',
    'confirm-exit:2:1:0:offline:',
    'confirm-exit:2:1:0:unknown:',
    'confirm-exit:2:1:0:operation:创建量化副本',
    'confirm-exit:2:0:0:operation:',
    'confirm-exit:2:0:0:operation:' + 'x'.repeat(65),
    'confirm-exit:2:1:0:active:a\nb',
    'confirm-exit:4294967296:1:0:active:',
    'confirm-exit:1:9999999999:0:active:',
    'confirm-exit:1:0:0:changed:extra',
    'confirm-exit:2:1:0:active:' + 'a'.repeat(257),
  ])
    assert.equal(readClosePrompt(bad), undefined)
  await send('confirm-exit:43:5:4:paused:模型 A:1')
  assert.deepEqual(closePrompt.value, {
    id: '43',
    running: 1,
    queued: 4,
    status: 'paused',
    names: '模型 A:1',
  })
  closeShown('42')
  closeShown('43')
  await send('dismiss-close:42')
  await decideClose('tray')
  await decideClose('shutdown')
  await send('save-exit:43')
  assert.deepEqual(out, ['ready', 'close-shown:43', 'close-tray:43', 'close-blocked:43'])
  await send('confirm-exit:44:1:0:active:A')
  await decideClose('detach')
  await decideClose('shutdown')
  await decideClose('shutdown')
  await send('service-closing:busy')
  await send('confirm-exit:45:1:0:active:B')
  assert.equal(closePrompt.value, undefined)
  assert.equal(serviceClosing.value, 'busy')
  await send('service-close-failed')
  assert.equal(serviceClosing.value, undefined)
  await send('confirm-exit:46:0:0:changed:')
  await decideClose('shutdown')
  await decideClose('detach')
  assert.deepEqual(out.slice(4), ['close-shutdown:44', 'close-detach:46'])
})

test('normal browsers retain the separate lightweight page', (t) => {
  const paths: string[] = []
  Object.assign(globalThis, {
    window: { chrome: {} },
    location: { replace: (path: string) => paths.push(path) },
  })
  t.after(() => {
    for (const key of ['window', 'location']) Reflect.deleteProperty(globalThis, key)
  })
  assert.equal(
    connectDesktop(() => true, showLightMonitor),
    undefined,
  )
  showLightMonitor()
  assert.deepEqual(paths, ['./monitor.html'])
})

test('only a hidden, saved session acknowledges its exact tray request', async (t) => {
  const out: string[] = []
  let modal = false,
    safe = false
  const webview = Object.assign(new EventTarget(), { postMessage: (data: string) => out.push(data) })
  const state = {
    hidden: false,
    documentElement: { dataset: { theme: 'light' } },
    querySelector: () => modal,
  }
  Object.assign(globalThis, { window: { chrome: { webview } }, document: state, HTMLElement: class {} })
  const done = connectDesktop(
    () => true,
    () => {},
    () => safe,
    () => out.push('cleared'),
  )
  t.after(() => {
    done?.()
    for (const k of ['window', 'document', 'HTMLElement']) Reflect.deleteProperty(globalThis, k)
  })
  async function signal(data: string) {
    webview.dispatchEvent(new MessageEvent('message', { data }))
    await Promise.resolve()
  }
  frame('minimize')
  await signal('park:1')
  state.hidden = true
  await signal('park:2')
  modal = true
  safe = true
  await signal('park:3')
  await signal('close')
  modal = false
  await signal('park:invalid')
  await signal('park:4')
  await signal('maximized')
  assert.equal(maximized.value, true)
  await signal('restored')
  assert.equal(maximized.value, false)
  assert.deepEqual(out, ['ready', 'minimize', 'unsaved', 'park-light:4', 'cleared', 'cleared'])
})

test('tray restore is one-shot and cannot apply history from a different draft', (t) => {
  const store = new Map<string, string>()
  const place = { hash: '#tray', pathname: '/', search: '' }
  const storage = {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => store.set(key, value),
    removeItem: (key: string) => store.delete(key),
  }
  Object.assign(globalThis, { localStorage: storage, location: place, history: { replaceState: () => {} } })
  t.after(() => {
    for (const k of ['localStorage', 'location', 'history']) Reflect.deleteProperty(globalThis, k)
  })
  const w = example()
  const ui: Session = {
    selected: [w.target],
    edge: '',
    library: true,
    inspector: true,
    parameterMode: true,
    panel: true,
    tab: '指标',
  }
  const prev = [{ ...w, name: 'before' }],
    next = [{ ...w, name: 'after' }]
  assert.ok(parkHistory(w, prev, next, ui))
  assert.equal(resumeHistory({ ...w, revision: w.revision + 1 }, [], []), undefined)
  assert.equal(store.size, 0)
  assert.ok(parkHistory(w, prev, next, ui))
  place.hash = '#runs'
  assert.equal(resumeHistory(w, [], []), undefined)
  place.hash = '#tray'
  const a: typeof prev = [],
    b: typeof next = []
  assert.deepEqual(resumeHistory(w, a, b), ui)
  assert.equal(a[0].name, 'before')
  assert.equal(b[0].name, 'after')
  assert.equal(store.size, 0)
  assert.equal(parkHistory(w, [{ ...w, name: 'x'.repeat(2000001) }], [], ui), false)
  assert.equal(store.size, 0)
  const primary = makePage(w)
  const second = makePage({ ...w, name: 'second' })
  primary.undo.push(prev[0])
  second.redo.push(next[0])
  const list = [primary, second]
  const raw = encodePages(list, primary)
  assert.ok(parkHistory(w, primary.undo, primary.redo, ui, list))
  const restored = decodePages(w, raw)
  const page = restored.active
  assert.deepEqual(resumeHistory(w, page.undo, page.redo, restored.pages), ui)
  assert.equal(page.undo[0].name, 'before')
  assert.equal(restored.pages[1].redo[0].name, 'after')
  assert.ok(parkHistory(w, primary.undo, primary.redo, ui, list))
  const stale = decodePages(w, raw)
  stale.pages[1].flow.revision++
  assert.equal(resumeHistory(w, stale.active.undo, stale.active.redo, stale.pages), undefined)
  assert.equal(stale.active.undo.length, 0)
  assert.equal(stale.pages[1].redo.length, 0)
  // A saved version can be in either direction. Restore its exact history
  // entry so undo/redo back to that version clears the unsaved indicator.
  const primaryDraft = makePage(w)
  const backgroundDraft = makePage({ ...w, name: 'other' })
  primaryDraft.undo.push(prev[0], primaryDraft.flow)
  backgroundDraft.redo.push(backgroundDraft.flow, next[0])
  primaryDraft.flow = { ...w, name: 'edited' }
  backgroundDraft.flow = {
    ...backgroundDraft.flow,
    nodes: w.nodes.map((node) => ({ ...node, x: node.x + 25 })),
  }
  const tabs = [primaryDraft, backgroundDraft]
  const cached = decodePages(primaryDraft.flow, encodePages(tabs, primaryDraft))
  assert.ok(parkHistory(primaryDraft.flow, primaryDraft.undo, primaryDraft.redo, ui, tabs))
  assert.deepEqual(
    resumeHistory(cached.active.flow, cached.active.undo, cached.active.redo, cached.pages),
    ui,
  )
  assert.ok(cached.pages.every((p) => modified(p)))
  cached.active.flow = cached.active.undo[1]
  cached.pages[1].flow = cached.pages[1].redo[0]
  assert.ok(cached.pages.every((p) => !modified(p)))
  storage.setItem('lp.canvas.park.v1', 'invalid')
  assert.equal(resumeHistory(w, a, b), undefined)
  assert.equal(a.length, 1)
  storage.setItem = () => {
    throw Error('quota')
  }
  assert.equal(parkHistory(w, prev, next, ui), false)
  forgetParkedHistory()
})
