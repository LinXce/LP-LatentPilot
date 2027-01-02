import assert from 'node:assert/strict'
import test from 'node:test'
import { example, link, newBlock, modelKey, node } from '../src/flow/graph.ts'
import { appendSubsets, emptySlot } from '../src/library/subsets.ts'
import { applyPreset, captureSubsets, applyPair, pairGroup } from '../src/library/bindings.ts'
import {
  changeOrder,
  collectionOf,
  representative,
  modifyEntry,
  selectedItem,
  validateCollection,
} from '../src/library/collections.ts'
import type { Item } from '../src/library/state.ts'

const entries: import('../src/library/collections.ts').Entry[] = [
  { name: 'Train', params: { 'data.directory': '@dir/a', 'data.repeats': 4 } },
  { name: 'Holdout', params: { 'data.directory': '@dir/b', 'data.validation_only': true } },
]
test('paired resources fill empty prompts only and keep their direction', () => {
  const group = validateCollection(
    'dataset',
    pairGroup({
      'data.slider_negative_dir': '@data/a',
      'data.slider_positive_dir': '@data/b',
      'data.slider_target': 'sky',
    }),
  )
  const w = example()
  const added = applyPair(w, group, '')
  const n = added.nodes.find((x) => x.id === added.selected)!
  assert.equal(n.params['data.slider_target'], 'sky')
  assert.equal(n.params['data.slider_negative_dir'], '@data/a')
  const changed = applyPair({ ...w, ...added }, { ...group, caption: 'different' }, n.id)
  assert.equal(changed.nodes.find((x) => x.id === n.id)?.params['data.slider_target'], 'sky')
})
test('group previews prefer the pipeline or transformer and show a component or search path when needed', () => {
  assert.equal(representative({ 'model.search_dirs': [], 'model.vae': '@local/v' }), '@local/v')
  assert.equal(representative({ 'model.search_dirs': ['@aux/a', '@aux/b'] }), '@aux/a')
  assert.equal(representative({ 'model.root': '@p', 'model.transformer': '@t' }), '@p')
  assert.equal(representative(entries[0].params), '@dir/a')
  assert.equal(representative({ 'model.search_dirs': [] }), '')
})

test('changing order follows the original primary, editing normalizes hidden controls without touching other entries', () => {
  const initial = { entries, primary: 0, note: 'test' }
  const added = changeOrder('dataset', initial, 0, 'add')
  assert.deepEqual(added.group.entries[2].params, { 'data.recursive': true, 'data.caption_format': 'auto' })
  const copied = changeOrder('dataset', initial, 0, 'copy')
  assert.equal(copied.group.entries[2].params['data.directory'], undefined)
  assert.deepEqual(copied.group.entries[2].params, {})
  assert.equal(initial.entries[0].params['data.repeats'], 4)
  const moved = changeOrder('dataset', initial, 1, 'up')
  assert.equal(moved.group.primary, 1)
  assert.equal(moved.current, 0)
  assert.equal(moved.group.entries[1].name, 'Train')
  const reselected = changeOrder('dataset', moved.group, 0, 'primary')
  assert.equal(reselected.group.primary, 0)
  const edited = modifyEntry('dataset', moved.group, 0, {
    params: {
      ...entries[1].params,
      'data.caption_format': 'layout_json',
      'data.prefix': 'no',
      'data.fixed_caption': 'no',
      'data.flip': true,
    },
  })
  const cleaned = validateCollection('dataset', edited)
  assert.deepEqual(cleaned.entries[0].params, {
    ...entries[1].params,
    'data.caption_format': 'layout_json',
  })
  assert.equal(edited.entries[0].params['data.flip'], true)
  assert.equal(changeOrder('dataset', moved.group, 1, 'delete').group.primary, 0)
  assert.deepEqual(initial.entries, entries)
  assert.throws(
    () => validateCollection('dataset', modifyEntry('dataset', initial, 0, { name: 'ｈoldout' })),
    /名称重复/,
  )
  assert.throws(
    () =>
      validateCollection(
        'dataset',
        modifyEntry('dataset', initial, 0, { params: { 'data.repeats': NaN } }),
      ),
    /无效数字/,
  )
})
test('model choices share the base but never mix paths or invalid statuses', () => {
  const model = collectionOf('model', { [modelKey]: 'krea2', 'model.root': '@m/a' })
  const initial = changeOrder('model', model, 0, 'add').group
  assert.deepEqual(initial.entries[1].params, { [modelKey]: 'krea2' })
  const group = modifyEntry('model', initial, 1, { params: { [modelKey]: 'anima', 'model.vae': '@m/b' } })
  assert.deepEqual(group.entries[0].params, { [modelKey]: 'anima', 'model.root': '@m/a' })
  assert.deepEqual(model.entries[0].params, { [modelKey]: 'krea2', 'model.root': '@m/a' })
  const row: Item = {
    kind: 'model',
    id: 'id',
    name: 'test',
    revision: 2,
    updated: 0,
    info: {},
    collection: group,
    payload: group.entries[0].params,
    issues: [{ index: 0, field: 'model.root', ref: '@m/a', message: 'missing' }],
  }
  assert.equal(selectedItem(row, 0).issues.length, 1)
  assert.deepEqual(selectedItem(row, 1).payload, group.entries[1].params)
  assert.deepEqual(selectedItem(row, 1).issues, [])
  assert.throws(() => selectedItem(row, 3), /已变更/)
})
test('batch attach reuses only a single untouched placeholder and preserves upstream order', () => {
  const w = example(),
    before = structuredClone(w)
  assert.ok(emptySlot(w, node(w, 'subset')))
  for (const id of ['subset', 'dataset']) {
    const change = appendSubsets(w, entries, id, 'Paris')
    assert.equal(change.selected, 'dataset')
    assert.equal(change.nodes.length, 7)
    assert.equal(change.edges.length, 6)
    const combined = { ...w, ...change }
    assert.deepEqual(captureSubsets(combined, node(combined, 'dataset')!).entries, [
      { name: 'Train', params: { 'data.directory': '@dir/a' } },
      { name: 'Holdout', params: { 'data.directory': '@dir/b' } },
    ])
    assert.deepEqual(combined.nodes.find((n) => n.label === 'Holdout')!.params, entries[1].params)
    assert.equal(node(combined, 'subset')!.label, 'Train')
    assert.deepEqual(node(combined, 'subset')!.params, entries[0].params)
    assert.equal(emptySlot(combined, node(combined, 'dataset')), undefined)
  }
  assert.deepEqual(w, before)
  const fresh = appendSubsets(w, entries, '', 'Paris')
  assert.equal(fresh.nodes.length, w.nodes.length + 3)
  assert.equal(fresh.nodes.find((n) => n.id === fresh.selected)?.label, 'Paris')
  const edited = example()
  node(edited, 'subset')!.params['data.repeats'] = 2
  assert.equal(emptySlot(edited, node(edited, 'dataset')), undefined)
  assert.equal(appendSubsets(edited, entries, 'dataset', 'Paris').nodes.length, 8)
  const shared = example()
  shared.nodes.push(newBlock('dataset', 0, 600, {}, 'second'))
  shared.edges.push(link('subset', 'second', 'subset'))
  assert.equal(emptySlot(shared, node(shared, 'subset')), undefined)
  const labelled = example()
  node(labelled, 'subset')!.label = 'my placeholder'
  assert.equal(emptySlot(labelled, node(labelled, 'dataset')), undefined)
})
test('duplicate aliases, recursive overlaps and bad input abort every part of an append', () => {
  const w = example()
  node(w, 'subset')!.params = { 'data.directory': '@x/library', 'data.recursive': true }
  const before = structuredClone(w)
  const alias = (ref: string) => ref.replace('@dir/b', '@x/library')
  assert.throws(() => appendSubsets(w, entries, 'dataset', '', alias), /相同目录/)
  assert.throws(
    () => appendSubsets(w, entries, 'dataset', '', (x) => x.replace('@dir/b', '@x/library/sub')),
    /递归/,
  )
  assert.throws(() => applyPreset(w, 'dataset', entries[1].params, 'dataset', false, alias), /相同目录/)
  assert.throws(() => appendSubsets(w, [...entries, entries[0]], 'dataset', ''), /相同目录/)
  assert.throws(
    () => appendSubsets(w, [entries[0], { name: 'x', params: { 'model.vae': 'bad' } }], 'dataset', ''),
    /无关/,
  )
  assert.deepEqual(w, before)
})
