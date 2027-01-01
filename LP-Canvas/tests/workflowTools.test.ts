import assert from 'node:assert/strict'
import test from 'node:test'
import contract from './contract-v1.json' with { type: 'json' }
import { offline } from '../src/flow/graph.ts'
import {
  favoriteKey,
  favoriteOrder,
  favorites,
  toggleFavorite,
  moveFavorite,
} from '../src/flow/favoriteFields.ts'
import { nextEvent, eventMarks, type Timeline } from '../src/flow/timeline.ts'
import { announce, noticeQuery, type Notices } from '../src/run/completion.ts'

const plan: Timeline = {
  ...contract.run_tools.timeline,
  rates: contract.run_tools.timeline.rates.map(([step, rate]) => [step, rate]),
}

test('favorite fields follow units, retain order and never store user values', () => {
  assert.equal(favoriteKey('training.max_epochs'), favoriteKey('training.max_steps'))
  assert.equal(favoriteKey('sample.every_epochs'), favoriteKey('sample.every_steps'))
  assert.equal(favoriteKey('data.resolution'), favoriteKey('data.megapixels'))
  assert.deepEqual(
    favoriteOrder('training.max_steps\ntraining.max_epochs\n@private/path\ntraining.batch_size'),
    ['training.duration', 'training.batch_size'],
  )
  toggleFavorite('training.max_steps')
  toggleFavorite('lora.rank')
  moveFavorite('lora.rank', -1)
  assert.deepEqual(favorites.value, ['lora.rank', 'training.duration'])
  toggleFavorite('training.max_epochs')
  toggleFavorite('lora.rank')
  assert.deepEqual(favorites.value, [])
})

test('the resume cursor, overlap and terminal policy match the engine contract', () => {
  for (const feature of contract.run_tools.features)
    assert.ok(offline.capabilities.features.includes(feature))
  assert.deepEqual(eventMarks(plan, plan.lanes.weights!), [3, 4, 6, 8, 9, 12])
  assert.deepEqual(eventMarks(plan, plan.lanes.states!), [3, 4, 6, 8, 9])
  assert.equal(nextEvent(plan, plan.lanes.states!, 9), undefined)
  assert.equal(nextEvent(plan, plan.lanes.weights!, 9), 12)
  assert.equal(nextEvent(plan, plan.lanes.weights!, 12), undefined)
})

test('dense schedules have bounded marks and exact lookups', () => {
  const huge = { ...plan, end: 100_000_000 }
  const lane = { ...plan.lanes.weights!, initial: true, count: 99_999_999, steps: 1 }
  const marks = eventMarks(huge, lane)
  assert.ok(marks.length <= 114)
  assert.equal(marks.at(0), 2)
  assert.equal(marks.at(-1), huge.end)
  assert.equal(nextEvent(huge, lane, 85_000_789), 85_000_790)
  assert.equal(nextEvent(huge, lane, 1), 2)
  assert.equal(nextEvent(huge, lane, 2), 3)
})

test('completion alerts are opt-in and ignore history, repeated polls and cancellations', () => {
  const data = new Map<string, string>()
  const storage = {
    getItem: (k: string) => data.get(k) ?? null,
    setItem: (k: string, v: string) => data.set(k, v),
  }
  const messages: string[] = []
  const sent: string[] = []
  class FakeNotification {
    static permission = 'granted'
    constructor(_: string, opts: { body: string }) {
      sent.push(opts.body)
    }
  }
  const globals = { localStorage: storage, sessionStorage: storage, Notification: FakeNotification }
  const old = Object.fromEntries(
    Object.keys(globals).map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]),
  )
  try {
    for (const [key, value] of Object.entries(globals))
      Object.defineProperty(globalThis, key, { configurable: true, value })
    const feed = (item: Notices) => announce(item, (s) => messages.push(s))
    const fixture = contract.run_tools.notices as Notices
    assert.equal(noticeQuery(), '')
    feed(fixture)
    assert.deepEqual(sent, [])
    data.set('lp.canvas.training-notices', 'system')
    feed({ cursor: 1, items: [] })
    assert.equal(noticeQuery(), '&notices=1')
    feed(fixture)
    feed(fixture)
    feed({ cursor: 3, items: [{ cursor: 3, id: 'z', name: 'z', status: 'canceled' }] })
    assert.deepEqual(sent, ['第二次 · 已完成'])
    assert.deepEqual(messages, sent)
    assert.equal(noticeQuery(), '&notices=3')
  } finally {
    for (const k of Object.keys(globals)) {
      if (old[k]) Object.defineProperty(globalThis, k, old[k]!)
      else Reflect.deleteProperty(globalThis, k)
    }
  }
})
