import assert from 'node:assert/strict'
import test from 'node:test'
import { example, link, newBlock, offline } from '../src/flow/graph.ts'
import { hints } from '../src/flow/hints.ts'
import { appendTraces, historyWindow, type Traces } from '../src/run/traces.ts'
import {
  geometry,
  closest,
  margin,
  width,
  project,
  zoomAt,
  windowAt,
  trendPath,
  axisTicks,
} from '../src/run/curves.ts'
import { comparisonIssues, parameterRows, type Experiment } from '../src/run/experiments.ts'
import { type Snapshot, type Progress, type Run, stageText } from '../src/run/protocol.ts'

const value = (step: number, validation_loss?: number) => ({ step, validation_loss, loss: 1 }) as Progress

test('axis ticks distinguish narrow learning rates without inventing endpoints', () => {
  const ordinary = axisTicks(0, 9)
  assert.deepEqual(
    ordinary.ticks.map((t) => t.label),
    ['9.000', '6.750', '4.500', '2.250', '0.000'],
  )
  assert.equal(ordinary.digits, 6)
  const flat = axisTicks(1e-6, 1e-6)
  assert.equal(flat.ticks.length, 1)
  assert.equal(flat.ticks[0].label, '1.000e-6')
  const narrow = axisTicks(1e-5, 1.0000004e-5)
  assert.equal(new Set(narrow.ticks.map((t) => t.label)).size, 5)
  assert.equal(narrow.digits, 8)
  assert.equal(Number(narrow.ticks[0].label), 1.0000004e-5)
  assert.equal(Number(narrow.ticks.at(-1)!.label), 1e-5)
  const adjacent = axisTicks(1, 1 + Number.EPSILON)
  assert.deepEqual(
    adjacent.ticks.map((t) => Number(t.label)),
    [1 + Number.EPSILON, 1],
  )
})

test('rendered trend contains every measurement and stays within local limits', () => {
  const points = [35, 35, 5, 50, 80, 51, 1].map((y, i) => ({ x: i * i * 3, y }))
  const [move, ...segments] = trendPath(points).split('C')
  assert.equal(move, 'M0.00,35.00')
  assert.equal(segments.length, points.length - 1)
  for (const [i, segment] of segments.entries()) {
    const a = points[i],
      b = points[i + 1]
    const [x1, y1, x2, y2, x, y] = segment.split(/[ ,]/).map(Number)
    assert.deepEqual({ x, y }, b)
    assert.ok(a.x <= x1 && x1 <= x2 && x2 <= x)
    const sign = Math.sign(y - a.y) || 1
    assert.ok((y1 - a.y) * sign >= 0 && (y2 - y1) * sign >= 0 && (y - y2) * sign >= 0)
  }
  assert.equal(trendPath([{ x: 1, y: 4 }]), '')
  assert.equal(
    trendPath([
      { x: 1, y: 4 },
      { x: 1, y: 3 },
      { x: 2, y: 5 },
    ]),
    'M1.00,4.00L1.00,3.00L2.00,5.00',
  )
})

test('long curves preserve peaks, the entire domain and exact readings at any zoom', () => {
  const rows = Array.from({ length: 200001 }, (_, i) => ({ step: 100 + i, value: 1 }))
  rows[33].value = 20
  rows[34].value = -5
  const chart = project([rows])!
  assert.deepEqual([chart.start, chart.end, chart.min, chart.max], [100, 200100, -5, 20])
  const line = chart.lines[0]
  assert.ok(line.points.length <= 2 * width + 2)
  assert.equal(line.points[0].step, 100)
  assert.equal(line.points.at(-1)?.step, 200100)
  assert.equal(line.at(margin + (width - 2 * margin) * 0.5)?.step, 100100)
  const full = { start: 100, end: 200100 }
  const zoom = zoomAt(full, full, 0.5, 0.25)
  assert.deepEqual(zoom, { start: 25100, end: 125100 })
  const left = windowAt(full, -10, 50)
  assert.deepEqual(left, { start: 100, end: 150 })
  assert.deepEqual(windowAt(full, 200100, 50), { start: 200050, end: 200100 })
  assert.equal(project([rows], left)?.lines[0].points.length, 51)
  assert.equal(project([[rows[0], rows.at(-1)!]], zoom), undefined)
  assert.deepEqual(zoomAt(full, { start: 200099, end: 200100 }, 0.5, 1), { start: 200099, end: 200100 })
  assert.deepEqual(zoomAt(full, zoom, 3, 0.5), full)
})

test('live and restored measurement windows retain sparse validation and fetch layer detail by sequence', () => {
  const table = { layers: [{ layer: 0, grad: 0.5, weight: 1, change: 0 }], channels: [] }
  const rows = Array.from({ length: 1000 }, (_, i) => ({ ...value(2001 + i), seq: 2501 + i }))
  const past: Traces = {
    validation: [value(99, 0)],
    gradients: [{ seq: 151, step: 100, gradient_layers: 1 }],
  }
  const { points, traces } = historyWindow({ events: rows, previous: past })
  assert.equal(traces.gradients[0].seq, 151)
  assert.equal(traces.validation[0].step, 99)
  assert.equal(points.length, 1000)
  const now = appendTraces(traces, [{ ...value(3001, 0.6), gradients: table, seq: 3501 }])
  assert.equal(now.latest?.gradients, table)
  assert.equal(now.validation.at(-1)?.gradients, undefined)
  assert.equal(now.gradients.at(-1)?.gradient_layers, 1)
  const last = appendTraces(
    now,
    rows.map((p, i) => ({ ...p, step: 3002 + i, validation_loss: i, gradients: table })),
  )
  assert.deepEqual([last.validation.length, last.gradients.length], [1000, 1000])
  assert.equal(last.gradients[0].step, 3002)
})

test('sparse validation curves use actual steps with shared bounds and no missing-value interpolation', () => {
  const a = [value(1), value(10, 3), value(11), value(40, 2)]
  const b = [value(15, 1), value(20, 3)]
  const chart = geometry([a, b], 'validation_loss')!
  assert.deepEqual([chart.min, chart.max, chart.start, chart.end], [1, 3, 10, 40])
  const [first, second] = chart.lines
  assert.equal(first.points[0].x, margin)
  assert.equal(first.points[1].x, width - margin)
  assert.equal(second.points[1].x, margin + (width - 2 * margin) / 3)
  assert.equal(closest(first.points, width / 2 - 1)?.step, 10)
  assert.equal(closest(second.points, width)?.step, 20)
  assert.equal(closest([], 4), undefined)
  assert.equal(geometry([[value(2), value(4, NaN)]], 'validation_loss'), undefined)
  assert.equal(geometry([[value(1, 0)]], 'validation_loss')!.lines[0].points[0].x, width / 2)
  assert.equal(
    stageText({
      status: 'running',
      activity: { event: 'validating', step: 52, total: 21, completed: 12 },
    } as Run),
    '第 52 步验证 12 / 21',
  )
})

test('comparison keeps nested strategy differences, hides paths and flags incompatible readings', () => {
  const experiment = (rank: number, id: string) =>
    ({
      row: { id },
      points: [{ validation_id: 'v' + rank, validation_loss: 1 }],
      snapshot: {
        input_digest: 'dataset',
        model_digest: 'model',
        engine: 'v',
        config: {
          training: { seed: 42 },
          output: { name: id },
          lora: { groups: [{ blocks: [11, 12], rank }] },
          data: { subsets: [{ directory: 'C:/private/images' }] },
        },
      },
    }) as unknown as Experiment
  const a = experiment(8, 'a'),
    b = experiment(16, 'b')
  assert.deepEqual(comparisonIssues(a, experiment(8, 'other')), [])
  assert.match(comparisonIssues(a, b).join(''), /验证图片/)
  b.snapshot.config.training.seed = 11
  b.snapshot.model_digest = null
  b.snapshot.input_digest = 'other'
  assert.equal(comparisonIssues(a, b).length, 4)
  b.snapshot.initialization_digest = 'other-stats'
  assert.match(comparisonIssues(a, b).join(''), /通道校准文件/)
  const rows = parameterRows(a.snapshot, b.snapshot)
  assert.deepEqual(
    rows.filter((r) => r.diff).map((r) => r.key),
    ['lora.groups.0.rank', 'training.seed'],
  )
  assert.ok(!JSON.stringify(rows).includes('private'))
  assert.equal(rows.find((r) => r.key.endsWith('blocks'))!.left, '11, 12')
  assert.deepEqual(parameterRows({ config: {} } as Snapshot, { config: {} } as Snapshot), [])
})

test('exclusive holdout choices are checked with split modules and shared fields', () => {
  const specs = offline.capabilities.nodes,
    fields = offline.catalogs['moss_image_base/lora'].fields
  const w = example(),
    dataset = w.nodes.find((n) => n.kind === 'dataset')!
  const held = newBlock('subset', 0, 0, { 'data.validation_only': true }, 'test')
  const rule = newBlock('validation', 0, 0, { 'data.validation_split': 0.2 }, 'rule')
  w.nodes.push(held, rule)
  w.edges.push(link('rule', 'dataset', 'validation'), link('test', 'dataset', 'subset'))
  const issue = hints(w, dataset, specs.dataset, fields)[0]
  assert.equal(issue.field, 'data.validation_split')
  assert.match(issue.message, /验证集来源冲突.*独立目录.*按比例/)
  const source = newBlock('value', 0, 0, { 'data.validation_split': 0 }, 'source')
  const linked = { ...w, nodes: [...w.nodes, source], edges: [...w.edges, link('source', 'rule', 'value')] }
  assert.deepEqual(hints(linked, dataset, specs.dataset, fields), [])
  const invalid = {
    ...w,
    nodes: w.nodes.filter((n) => n.id !== 'subset'),
    edges: w.edges.filter((e) => e.source !== 'subset'),
  }
  assert.match(hints(invalid, dataset, specs.dataset, fields)[0].message, /保留一个用于训练的目录/)
})
