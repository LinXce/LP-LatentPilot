import assert from 'node:assert/strict'
import test from 'node:test'
import { eventClusters, groupMarkers, marker, type EventRecord } from '../src/run/curveEvents.ts'
import { geometry, series, stepX, width, margin, wheelWindow, zoomAt } from '../src/run/curves.ts'
import type { Progress } from '../src/run/protocol.ts'

test('curve wheel input preserves each anchor and leaves exhausted axes to the parent', () => {
  const full = { start: 101, end: 8101 }
  const rect = { left: 30, width: width * 2 }
  const left = { deltaX: 0, deltaY: -80, shiftKey: false, clientX: 30 }
  const right = { ...left, clientX: 30 + rect.width }
  const zoomed = wheelWindow(full, full, left, rect)!
  assert.deepEqual(zoomed, zoomAt(full, full, 0.75, 0))
  assert.deepEqual(wheelWindow(full, zoomed, right, rect), zoomAt(full, zoomed, 0.75, 1))
  const shift = wheelWindow(full, zoomed, { ...left, shiftKey: true, deltaY: rect.width / 4 }, rect)
  assert.deepEqual(shift, { start: 1601, end: 7601 })
  assert.deepEqual(wheelWindow(full, zoomed, { ...left, deltaX: rect.width / 4 }, rect), shift)
  assert.equal(wheelWindow(full, full, { ...left, deltaY: 10 }, rect), undefined)
  assert.equal(wheelWindow(full, full, { ...left, shiftKey: true }, rect), undefined)
  assert.equal(wheelWindow(full, { start: 101, end: 102 }, left, rect), undefined)
  assert.equal(wheelWindow(full, full, left, { ...rect, width: 0 }), undefined)
})

test('only actual completion, measured validation, and acknowledged controls mark a step', () => {
  const rows: EventRecord[] = [
    { event: 'saving', step: 8, seq: 1 },
    { event: 'activation_policy', seq: 2 },
    { event: 'progress', step: 4, seq: 3 },
    { event: 'sample_progress', step: 8, seq: 4 },
    { event: 'live', live: { step: 4, pending: 'save' }, seq: 5, message: 'pending' },
    { event: 'sample', step: -1, seq: 6 },
    { event: 'export', step: NaN, seq: 7 },
  ]
  for (const e of rows) assert.equal(marker(e), undefined)
  assert.equal(
    marker({ event: 'live', live: { step: 63, pending: '' }, message: '暂停', seq: 12 })!.step,
    63,
  )
  assert.equal(marker({ event: 'progress', step: 88, validation_loss: 0, seq: 22 })!.category, 'validation')
  assert.equal(marker({ event: 'sample', step: 0, seq: 2 })!.step, 0)
})
test('multiple saves and samples at one step remain distinct and filterable', () => {
  const events = [
    'sample',
    'sample',
    'sample_error',
    'export',
    'export',
    'checkpoint',
    'activation_policy',
    'residency',
  ].map((event, i) => marker({ event, seq: i + 1, step: 120, ema: i === 4 })!)
  const groups = groupMarkers(events, new Set())
  assert.equal(groups.length, 1)
  assert.deepEqual(
    groups[0].items.slice(0, 5).map((e) => e.label),
    ['采样 2 张', '采样失败', '普通权重', 'EMA 权重', '续训检查点'],
  )
  assert.equal(groups[0].items[0].seq, 1)
  assert.equal(events[0].label, '采样')
  assert.equal(groupMarkers(events, new Set(['export', 'memory']))[0].items.length, 3)
})
test('dense histories coalesce on screen and expand to their recorded coordinates', () => {
  const groups = groupMarkers(
    Array.from({ length: 50000 }, (_, i) => marker({ event: 'export', seq: i + 1, step: i + 101 })!),
    new Set(),
  )
  for (const pixels of [300, 980]) {
    const clusters = eventClusters(groups, { start: 101, end: 50100 }, pixels)
    assert.ok(clusters.length <= Math.ceil(pixels / 23))
    assert.equal(
      clusters.reduce((s, r) => s + r.count, 0),
      50000,
    )
    const view = { start: 145, end: 148 }
    const zoom = eventClusters(groups, view, pixels)
    assert.deepEqual(
      zoom.map((e) => e.first.step),
      [145, 146, 147, 148],
    )
    assert.equal(zoom[0].x, margin)
    assert.equal(zoom.at(-1)!.x, width - margin)
    assert.equal(stepX(12, { start: 12, end: 12 }), width / 2)
    const row = (step: number) => ({ step, loss: step / 8 }) as Progress
    assert.equal(geometry([[row(145), row(147), row(148)]], 'loss')!.lines[0].points[1].x, zoom[2].x)
  }
})
test('GPU history only contains allocator samples measured at that update', () => {
  const points = [
    { step: 1, allocated_mib: 23, reserved_mib: 45 },
    { step: 2, peak_allocated_mib: 128 },
    { step: 3, allocated_mib: 0 },
  ] as Progress[]
  assert.deepEqual(series(points, 'allocated_mib'), [
    { step: 1, value: 23 },
    { step: 3, value: 0 },
  ])
  assert.deepEqual(series(points, 'reserved_mib'), [{ step: 1, value: 45 }])
})
