import assert from 'node:assert/strict'
import test from 'node:test'
import { example, offline, newBlock, link, node, readWorkflow } from '../src/flow/graph.ts'
import { expandParts, mergeParts, makePart, effective, parts } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import { templates, compareTemplate, availableTemplates } from '../src/flow/templates.ts'
import { groups, width, height, icons } from '../src/flow/visual.ts'
import { hints } from '../src/flow/hints.ts'
import type { Workflow, Block } from '../src/flow/types.ts'

const specs = offline.capabilities.nodes
const version = offline.capabilities.engine_version
const fields = offline.catalogs['moss_image_base/lora'].fields
const split = (w: Workflow, host: Block, only?: string) => ({ ...w, ...expandParts(w, host, specs, only) })
const merge = (w: Workflow, host: Block, only?: string) => ({ ...w, ...mergeParts(w, host, specs, only) })

test('every module is exposed, siblings are disjoint, and child fields belong to their host', () => {
  assert.deepEqual(groups.flatMap((g) => g.kinds).sort(), Object.keys(specs).sort())
  const seen = new Set<string>()
  for (const [kind, s] of Object.entries(specs)) {
    assert.ok(icons[kind])
    if (!s.module) continue
    assert.ok(specs[s.module.host].inputs.some((p) => p.id === kind && p.module && !p.required))
    for (const key of s.module.fields) {
      const parent = specs[s.module.host].module
      if (parent) assert.ok(parent.fields.includes(key))
      else assert.equal(fields[key].owner, s.module.host === 'new_lora' ? 'adapter' : s.module.host)
      const pair = s.module.host + ' / ' + key
      assert.ok(!seen.has(pair))
      seen.add(pair)
    }
  }
  assert.equal(Object.values(specs).filter((s) => s.module).length, 21)
  assert.equal(availableTemplates([]).length, 5)
  assert.equal(availableTemplates(offline.capabilities.features).length, 15)
})

test('only offer model templates that the connected service can execute', () => {
  const features = offline.capabilities.features
  const old = availableTemplates(features.filter((f) => f !== 'warmup_ratio'))
  assert.ok(!old.some((t) => t.title.includes('Muon')))
  assert.equal(old.length, 14)
  const names = availableTemplates(features, { 'krea2/lora': {}, 'anima/lokr': {} }).map((t) => t.title)
  assert.equal(names.length, 2)
  assert.ok(names.some((name) => name.startsWith('Krea 2')))
  assert.ok(names.includes('数据处理与预览'))
  assert.ok(
    !availableTemplates(features, { 'moss_image_base/lora': {} }).some((t) => t.create === compareTemplate),
  )
})

test('all compact inputs split into editable nodes and restore without discarded values or exports of drafts', () => {
  const base = templates.find((t) => t.title === 'MOSS 16 GB · 1024')!.create()
  const train = node(base, 'train')!
  train.params['training.loss'] = 'mae'
  train.inactive = { 'training.huber_delta': 0.22 }
  const original = structuredClone(base)
  let expanded = base
  for (const host of base.nodes) {
    if (!parts(expanded, host).length) continue
    expanded = split(expanded, host)
    assert.deepEqual(effective(expanded, host), host.params)
  }
  assert.deepEqual(base, original)
  const sent = exchange(expanded, version)
  assert.deepEqual(readWorkflow(JSON.stringify(sent)), sent)
  assert.equal(expanded.nodes.length, base.nodes.length + 17)
  for (const n of sent.nodes) {
    assert.ok(!n.inactive && !n.drafts)
    for (const p of parts(sent, n)) {
      if (n.kind === 'precision') {
        assert.equal(p.kind, 'kernels')
        assert.ok(!p.source)
        continue
      }
      assert.ok(p.source)
      for (const k of p.fields) assert.ok(!(k in n.params))
    }
  }
  for (const n of expanded.nodes.slice(base.nodes.length)) {
    for (const m of expanded.nodes)
      if (m !== n)
        assert.ok(
          n.x + width(n) <= m.x ||
            m.x + width(m) <= n.x ||
            n.y + height(n) <= m.y ||
            m.y + height(m) <= n.y,
        )
  }
  let small = expanded
  for (const host of base.nodes) if (parts(small, host).length) small = merge(small, host)
  assert.deepEqual(JSON.parse(JSON.stringify(small)), original)
})

test('two branches can share one policy, merge copies its value only into the chosen owner', () => {
  const w = compareTemplate(),
    a = node(w, 'train-a')!,
    b = node(w, 'train-b')!
  a.params['training.loss'] = 'mae'
  b.params['training.loss'] = 'mse'
  const both = split(w, a, 'loss'),
    loss = both.nodes.at(-1)!
  loss.params = { 'training.loss': 'huber', 'training.huber_delta': 0.4 }
  both.edges.push(link(loss.id, b.id, 'loss'))
  assert.deepEqual(effective(both, a)['training.huber_delta'], 0.4)
  assert.equal(effective(both, b)['training.loss'], 'huber')
  const first = merge(both, a, 'loss')
  assert.equal(node(first, a.id)!.params['training.loss'], 'huber')
  assert.ok(node(first, loss.id))
  assert.equal(node(first, b.id)!.params['training.loss'], 'mse')
  assert.equal(effective(first, b)['training.loss'], 'huber')
  assert.ok(!node(merge(first, b), loss.id))
  loss.params = {}
  assert.equal(effective(both, a)['training.loss'], undefined)
  assert.ok(!('training.loss' in node(exchange(both, version), b.id)!.params))
})

test('model selection, EMA and prompt checks follow connected sources and undo on disconnect', () => {
  const w = example(),
    model = node(w, 'model')!,
    train = node(w, 'train')!
  const sample = newBlock('sample', 380, 820, { 'sample.use_ema': true, 'sample.every_steps': 5 }, 'sample')
  w.nodes.push(sample)
  w.edges.push(link('sample', 'train', 'sample'))
  let expanded = split(w, model, 'vae')
  expanded.nodes.at(-1)!.params['model.vae'] = '@models/vae'
  expanded = split(expanded, train, 'ema')
  expanded.nodes.at(-1)!.params['training.ema_window'] = 0.2
  expanded = split(expanded, sample, 'prompts')
  expanded.nodes.at(-1)!.params['sample.prompts'] = ['red']
  for (const n of [model, sample, train]) assert.deepEqual(hints(expanded, n, specs[n.kind], fields), [])
  assert.ok(hints(w, model, specs.model, fields).length)
  assert.equal(hints(w, sample, specs.sample, fields).length, 2)
})

test('a future version or malformed connector does not silently mask an inline setting', () => {
  const w = example(),
    train = node(w, 'train')!
  train.params['training.loss'] = 'mae'
  const expanded = split(w, train, 'loss')
  expanded.nodes.at(-1)!.version = 2
  assert.equal(effective(expanded, train)['training.loss'], 'mae')
  assert.equal(node(exchange(expanded, version), train.id)!.params['training.loss'], 'mae')
  assert.throws(() => merge(expanded, train))
})

test('drag creation inherits hidden drafts and duplicate inputs cannot discard the host value', () => {
  const w = example(),
    train = node(w, 'train')!
  train.params = { 'training.loss': 'mae', 'training.max_steps': 10 }
  train.inactive = { 'training.huber_delta': 0.6 }
  const part = makePart(train, 'loss', specs.loss.module!.fields, 22, 66)
  assert.deepEqual(part.params, { 'training.loss': 'mae' })
  assert.deepEqual(part.inactive, train.inactive)
  const expanded = split(w, train, 'loss')
  const bad = {
    ...expanded,
    nodes: [...expanded.nodes, part],
    edges: [...expanded.edges, link(part.id, train.id, 'loss')],
  }
  assert.equal(parts(bad, train).find((p) => p.kind === 'loss')?.invalid, true)
  assert.equal(node(exchange(bad, version), train.id)?.params['training.loss'], 'mae')
  assert.throws(() => merge(bad, train))
  const stray = {
    ...expanded,
    edges: [...expanded.edges, link('model', expanded.nodes.at(-1)!.id, 'base')],
  }
  assert.throws(() => merge(stray, train))
})
