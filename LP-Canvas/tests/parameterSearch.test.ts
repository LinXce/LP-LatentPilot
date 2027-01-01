import assert from 'node:assert/strict'
import test from 'node:test'
import { offline } from '../src/flow/catalog.ts'
import { intervals } from '../src/flow/intervals.ts'
import type { ParameterRow } from '../src/flow/parameterRows.ts'
import {
  matchingRows,
  modifiedRows,
  parameterPages,
  parameterSearch,
  stableFields,
} from '../src/flow/parameterSearch.ts'

const tables = Object.values(offline.catalogs)
function row(key: string, extra: Partial<ParameterRow> = {}): ParameterRow {
  const f = extra.f ?? tables[0].fields[key]
  return {
    key,
    f,
    value: f.default,
    resetValue: f.default,
    interval: undefined,
    secondInterval: undefined,
    placeholder: undefined,
    modified: false,
    required: false,
    policy: undefined,
    autoSelect: false,
    followsTarget: false,
    allowed: true,
    order: 0,
    ...extra,
  }
}

test('unchanged visible fields retain identity while dependency, order, catalog and policy changes invalidate', () => {
  const a = row('training.batch_size')
  const b = row('runtime.compute_mode')
  const initial = [a, b]
  assert.equal(stableFields([{ ...a }, { ...b }], initial), initial)
  assert.notEqual(stableFields([b, a], initial), initial)
  for (const change of [
    { allowed: false },
    { required: true },
    { placeholder: 'shared' },
    { value: 42 },
    { modified: true },
    { policy: 'manual' as const },
    { autoSelect: true },
    { f: { ...b.f } },
  ]) {
    const changed = [a, { ...b, ...change }]
    assert.equal(stableFields(changed, initial), changed)
  }
})

test('multi-branch search matches every catalog in the same order as direct editing', () => {
  const groups = tables.map((table) => Object.entries(table.fields).map(([key, f]) => row(key, { f })))
  for (const query of [
    '',
    'training.',
    'LoRA+',
    '字幕',
    '16 GB',
    'Adaw 8bit',
    'Muon 8-bit',
    'data.resolution',
    '步数',
    'training.batch_size',
    '没有这个字段',
  ]) {
    const filter = parameterSearch(query)
    for (const rows of groups) {
      const expected = matchingRows(rows, query)
      assert.deepEqual(
        filter(rows).map((r) => r.key),
        expected.map((r) => r.key),
      )
    }
  }
})
test('one search reuses field descriptions but never skips linked controls, interval partners or different choices', () => {
  const target = row('lora.targets')
  const custom = row('lora.projections', { followsTarget: true, modified: true })
  const pair = [target, custom]
  const group = [...pair, row('training.optimizer')]
  assert.deepEqual(parameterSearch('lora.projections')(group), pair)
  assert.deepEqual(modifiedRows(group), pair)
  const interval = { ...intervals[0], mode: 'both' as const, primary: intervals[0].steps }
  const first = row(interval.steps, { interval })
  const second = row(interval.epochs, { secondInterval: interval, modified: true })
  const records = [first, second, target]
  assert.deepEqual(parameterSearch(interval.epochs)(records), [first, second])
  assert.deepEqual(modifiedRows(records), [first, second])
  const filter = parameterSearch('adaw8bit')
  const optimizer = row('training.optimizer')
  assert.deepEqual(filter([optimizer]), [optimizer])
  assert.deepEqual(filter([{ ...optimizer, f: { ...optimizer.f, choices: ['muon'] } }]), [])
})

test('broad searches page whole nodes and preserve the order of all hits', () => {
  const groups = [1, 127, 13, 137, ...Array(23).fill(1)].map((length, id) => ({
    id,
    visible: Array.from({ length }, (_, key) => key),
  }))
  const result = parameterPages(groups, true)
  assert.deepEqual(
    result.map((page) => page.length),
    [2, 1, 1, 18, 5],
  )
  assert.deepEqual(result.flat(), groups)
  assert.ok(result.flat().every((entry, i) => entry === groups[i]))
  assert.deepEqual(
    parameterPages(groups, false).map((page) => page.length),
    [18, 9],
  )
  assert.deepEqual(parameterPages([], true), [[]])
})
