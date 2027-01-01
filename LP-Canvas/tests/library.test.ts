import assert from 'node:assert/strict'
import test from 'node:test'
import { capture, applyPreset, modelPaths } from '../src/library/bindings.ts'
import { before, example, link, modelKey, newBlock, node, offline } from '../src/flow/graph.ts'
import { effective, expandParts } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import { changeModel } from '../src/flow/modelSwitch.ts'
import type { Workflow } from '../src/flow/types.ts'

const specs = offline.capabilities.nodes
const set = (w: Workflow, key: string) => capture(w, node(w, key)!, 'dataset')
const model = (w: Workflow, key = 'model') => capture(w, node(w, key)!, 'model')
const paths = {
  [modelKey]: 'anima',
  'model.root': '@models_new',
  'model.search_dirs': ['@models_new/extra'],
  'model.vae': '@models_new/vae',
}
const data = {
  'data.directory': '@data_new',
  'data.caption_format': 'text',
  'data.repeats': 5,
  'data.flip': true,
}

test('saved models include effective paths, never cache, network or training settings', () => {
  const w = example(),
    base = node(w, 'model')!
  Object.assign(base.params, {
    'model.offline': true,
    'model.max_download_gib': 3,
    'model.cache_dir': '@cache_local',
    'model.transformer': '@models_a/old',
    'model.root': '@models_a',
  })
  const expanded = { ...w, ...expandParts(w, base, specs) }
  const beforeApply = structuredClone(expanded)
  const first = { ...expanded, ...applyPreset(expanded, 'model', paths, base.id) }
  assert.deepEqual(expanded, beforeApply)
  assert.deepEqual(model(first), paths)
  assert.equal(before(first, base.id, 'vae')!.params['model.vae'], paths['model.vae'])
  assert.equal(before(first, base.id, 'dit')!.params['model.transformer'], undefined)
  assert.equal(node(first, base.id)!.params['model.offline'], true)
  assert.equal(node(first, base.id)!.params['model.cache_dir'], '@cache_local')
  const sent = exchange(first, 'test')
  assert.equal(node(sent, 'model')!.params['model.vae'], undefined)
  assert.equal(
    sent.nodes.some((n) => n.drafts),
    false,
  )
  const back = { ...first, nodes: changeModel(first, node(first, base.id)!, 'moss_image_base') }
  assert.equal(model(back)['model.transformer'], '@models_a/old')
  assert.equal(model(back)['model.root'], '@models_a')
  assert.equal(model(back)['model.search_dirs'], undefined)
  assert.deepEqual(model({ ...back, nodes: changeModel(back, node(back, base.id)!, 'anima') }), paths)
})

test('only the selected recipient of a shared model part changes', () => {
  const w = example()
  const parent = newBlock('model', 500, 500, {}, 'sibling')
  const child = newBlock('vae', 0, 600, { 'model.vae': '@models_a/existing' }, 'vae')
  w.nodes.push(parent, child)
  w.edges.push(link('vae', 'model', 'vae'), link('vae', 'sibling', 'vae'))
  const old = structuredClone(w)
  const applied = { ...w, ...applyPreset(w, 'model', paths, 'model') }
  assert.deepEqual(w, old)
  assert.equal(model(applied, 'sibling')['model.vae'], '@models_a/existing')
  assert.equal(before(applied, 'sibling', 'vae')!.id, child.id)
  assert.equal(model(applied)['model.vae'], paths['model.vae'])
  assert.notEqual(before(applied, 'model', 'vae')!.id, child.id)
  const restored = { ...applied, nodes: changeModel(applied, node(applied, 'model')!, 'moss_image_base') }
  assert.equal(model(restored)['model.vae'], '@models_a/existing')
  assert.equal(model(restored, 'sibling')['model.vae'], '@models_a/existing')
  for (const key of modelPaths) assert.equal(model(applied)[key], paths[key as keyof typeof paths])
})

test('directory replacement preserves user caption, repeat and augmentation values, a full preset updates their owners', () => {
  const w = example()
  const host = node(w, 'subset')!
  host.params = {
    'data.directory': '@data_old',
    'data.repeats': 2,
    'data.caption_format': 'fixed',
    'data.fixed_caption': 'old',
    'data.weight': 0.5,
  }
  const expanded = { ...w, ...expandParts(w, host, specs) }
  const only = { ...expanded, ...applyPreset(expanded, 'dataset', data, host.id, true) }
  assert.deepEqual(set(only, 'subset'), { ...host.params, 'data.directory': '@data_new' })
  const all = { ...expanded, ...applyPreset(expanded, 'dataset', data, host.id) }
  assert.deepEqual(set(all, 'subset'), data)
  assert.equal(before(all, host.id, 'caption')!.params['data.fixed_caption'], undefined)
  assert.equal(before(all, host.id, 'augment')!.params['data.flip'], true)
  assert.deepEqual(set(expanded, 'subset'), host.params)
})

test('a shared caption node with its own value provider stays independent for both subsets', () => {
  const w = example()
  const other = newBlock('subset', 0, 750, { 'data.directory': '@data_other' }, 'other')
  const cap = newBlock('caption', 0, 910, {}, 'cap')
  const val = newBlock('value', 0, 1100, { 'data.prefix': 'old' }, 'prefix')
  w.nodes.push(other, cap, val)
  w.edges.push(
    link('prefix', 'cap', 'value'),
    link('cap', 'other', 'caption'),
    link('cap', 'subset', 'caption'),
    link('other', 'dataset', 'subset'),
  )
  const unchanged = {
    ...w,
    ...applyPreset(w, 'dataset', { 'data.directory': '@data_new', 'data.prefix': 'old' }, 'subset'),
  }
  assert.equal(unchanged.nodes.length, w.nodes.length)
  assert.equal(before(unchanged, 'subset', 'caption')!.id, 'cap')
  const applied = { ...w, ...applyPreset(w, 'dataset', { ...data, 'data.prefix': 'new' }, 'subset') }
  assert.equal(set(applied, 'other')['data.prefix'], 'old')
  assert.equal(set(applied, 'subset')['data.prefix'], 'new')
  assert.equal(set(w, 'subset')['data.prefix'], 'old')
  assert.equal(applied.nodes.length, w.nodes.length + 2)
  assert.equal(before(applied, 'other', 'caption')!.id, 'cap')
  assert.notEqual(before(applied, 'subset', 'caption')!.id, 'cap')
})

test('append preserves order, rejects duplicate directory or unrelated fields, and supports a blank canvas', () => {
  const w = example()
  node(w, 'subset')!.params = { 'data.directory': '@data_first' }
  const appended = { ...w, ...applyPreset(w, 'dataset', data, 'dataset') }
  assert.deepEqual(
    appended.edges.filter((e) => e.port === 'subset').map((e) => e.source),
    ['subset', appended.selected],
  )
  assert.deepEqual(effective(appended, node(appended, appended.selected)!), data)
  assert.throws(() => applyPreset(appended, 'dataset', data, 'dataset'), /相同目录/)
  assert.throws(() => applyPreset(appended, 'dataset', data, 'subset'), /相同目录/)
  assert.throws(() => applyPreset(w, 'model', { ...paths, 'model.offline': false }, 'model'), /无关的参数/)
  assert.throws(() => applyPreset(w, 'dataset', data, 'model'), /不匹配/)
  assert.throws(() => applyPreset(w, 'dataset', data, 'notfound'), /已更改/)
  const blank = { ...w, nodes: [], edges: [], target: '' }
  const first = { ...blank, ...applyPreset(blank, 'model', paths, '') }
  const next = { ...first, ...applyPreset(first, 'dataset', data, '') }
  assert.deepEqual(model(next, first.selected), paths)
  assert.deepEqual(set(next, next.selected), data)
})
