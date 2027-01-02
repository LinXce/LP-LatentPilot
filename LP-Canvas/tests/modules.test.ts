import assert from 'node:assert/strict'
import test from 'node:test'
import { example, offline, newBlock, link, node, readWorkflow } from '../src/flow/graph.ts'
import { expandParts, mergeParts, makePart, effective, parts } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import { templates, compareTemplate, availableTemplates } from '../src/flow/templates.ts'
import { groups, width, height, icons } from '../src/flow/visual.ts'
import { hints } from '../src/flow/hints.ts'
import type { Workflow, Block } from '../src/flow/types.ts'

import {
  filterTemplates,
  previousPlacement,
  templateHint,
  templateList,
} from '../src/flow/templateSearch.ts'

test('both pickers offer three training goals per family and keep examples out of the starting list', () => {
  const start = templateList(templates, 'Base', false)
  assert.deepEqual(start.variants, ['Base', 'SFT'])
  assert.deepEqual(
    start.items.map((t) => t.title),
    [
      'MOSS-Image Base · 快速试训',
      'MOSS-Image Base · 常规训练',
      'MOSS-Image Base · Slider LoRA',
      'Anima Base · 快速试训',
      'Anima Base · 常规训练',
      'Anima Base · Slider LoRA',
      'Krea 2 RAW · 快速试训',
      'Krea 2 RAW · 常规训练',
      'Krea 2 RAW · Slider LoRA',
    ],
  )
  assert.deepEqual([...new Set(start.items.map((t) => t.group))], ['MOSS-Image', 'Anima', 'Krea 2'])
  const alternate = templateList(templates, 'SFT', false)
  assert.deepEqual(
    alternate.items.slice(0, 3).map((t) => t.title),
    ['MOSS-Image SFT · 快速试训', 'MOSS-Image SFT · 常规训练', 'MOSS-Image SFT · Slider LoRA'],
  )
  assert.deepEqual(start.items.slice(3), alternate.items.slice(3))
  const expanded = templateList(templates, 'Base', true)
  assert.deepEqual(expanded.items.slice(0, start.items.length), start.items)
  assert.deepEqual(
    expanded.items.slice(start.items.length),
    templates.filter((t) => !t.start),
  )
  assert.equal(new Set(templates.map((t) => t.title)).size, templates.length)
  const offered = availableTemplates([], { 'moss_image_base/lora': {} })
  assert.deepEqual(
    offered.map((t) => t.title),
    ['MOSS-Image Base · 快速试训', 'MOSS 单任务', 'MOSS · INT8 测速', '从已有保存点继续'],
  )
})
test('search can reach an unselected version or collapsed example without changing the graph', () => {
  const lookup = (q: string) => templateList(filterTemplates(templates, q), 'Base', false)
  assert.deepEqual(lookup('moss_image_sft').variants, ['SFT'])
  assert.equal(lookup('MOSS SFT · 50 轮').items[0].start?.variant, 'SFT')
  assert.deepEqual(
    lookup('MOSS · 训练中采样').items.map((t) => t.title),
    ['MOSS · 训练中采样'],
  )
  assert.deepEqual(lookup('不存在').items, [])
  for (const recipe of templates) {
    for (const title of [recipe.title, ...(recipe.aliases ?? [])])
      assert.deepEqual(lookup(title).items, [recipe])
  }
})
test('template filters share model, purpose and resume searches without making previews', () => {
  const names = (query: string) => filterTemplates(templates, query).map((t) => t.title)
  assert.deepEqual(
    names('ＭＯＳＳ'),
    templates.filter((t) => t.group.startsWith('MOSS')).map((t) => t.title),
  )
  assert.deepEqual(names(' 预热  moss '), ['MOSS-Image Base · 常规训练', 'MOSS-Image SFT · 常规训练'])
  for (const size of [24, 16, 8, 4]) {
    const results = names(size + ' GB')
    assert.equal(results.length, 4)
    assert.deepEqual(
      results,
      templates.filter((t) => t.baseRecipe).map((t) => t.title),
    )
    assert.deepEqual(names(size + 'G'), results)
    assert.deepEqual(names(size + 'GiB'), results)
    assert.deepEqual(names('Krea 2 ' + size + ' GB'), [results[3]])
    assert.deepEqual(names(size + 'gb sft'), [results[1]])
    for (const term of [
      'MOSS · ' + size + ' GB Muon',
      'MOSS SFT · ' + size + ' GB',
      'Anima Base · ' + size + ' GB LoRA',
      'Krea 2 RAW · ' + size + ' GB LoRA',
    ]) {
      assert.equal(previousPlacement(templates, term), 'g' + size)
      assert.ok(templateHint(templates, term).includes('显存档位'))
      const [recipe] = filterTemplates(templates, term)
      assert.equal(node(recipe.create(), 'runtime')!.params['runtime.vram_budget_gib'], undefined)
    }
  }
  for (const name of [
    'MOSS 16 GB · 1024',
    'Krea 2 RAW · 16 GB',
    'MOSS 16 GB · INT8 测速',
    'MOSS · 512 试训',
  ]) {
    assert.equal(previousPlacement(templates, name), undefined)
    assert.equal(templateHint(templates, name), '')
  }
  assert.deepEqual(names('４ ＧＢ'), names('4 GB'))
  assert.deepEqual(names('MOSS 16 GB · 1024'), ['MOSS · 训练中采样'])
  assert.deepEqual(names('Krea 2 RAW · 16 GB'), ['Krea 2 RAW · 快速试训'])
  assert.deepEqual(names('MOSS · 16 GB Muon'), ['MOSS-Image Base · 常规训练'])
  assert.deepEqual(names('Muon 4GB SFT'), ['MOSS-Image SFT · 常规训练'])
  assert.deepEqual(
    names('Muon'),
    templates.filter((t) => t.group.startsWith('MOSS') && /Muon/.test(t.summary)).map((t) => t.title),
  )
  assert.ok(names('Muon').includes('MOSS · 训练中采样'))
  assert.ok(names('Muon').includes('MOSS · INT8 测速'))
  assert.deepEqual(
    names('AdamW'),
    templates.filter((t) => ['Anima', 'Krea 2'].includes(t.group)).map((t) => t.title),
  )
  assert.deepEqual(names('低显存'), names('4GB'))
  assert.deepEqual(names('MOSS · 低显存 Muon'), ['MOSS-Image Base · 常规训练'])
  assert.equal(names('显存优先').length, 1)
  assert.deepEqual(names('ultra-low vram'), names('极低显存'))
  assert.deepEqual(names('low_vram'), names('低显存'))
  assert.deepEqual(names('MOSS Base 极低显存'), ['MOSS · 512 试训'])
  assert.deepEqual(names('512 anima'), [])
  assert.ok(templates.every((t) => !/\d+ GB|低显存/.test(t.title)))
  assert.deepEqual(
    names('Krea-2'),
    templates.filter((t) => t.group === 'Krea 2').map((t) => t.title),
  )
  assert.deepEqual(names('续训'), ['从已有保存点继续'])
  assert.deepEqual(names('checkpoint'), names('续训'))
  assert.equal(names('微调与对比').length, 4)
  assert.deepEqual(
    names('  '),
    templates.map((t) => t.title),
  )
})

test('template names describe the task and both old and current titles resolve to one recipe', () => {
  for (const item of templates) {
    assert.doesNotMatch(item.title, /Muon|AdamW|Lion/i)
    assert.equal(item.create().name, item.title)
    for (const name of [item.title, ...(item.aliases ?? [])]) {
      if (name) assert.deepEqual(filterTemplates(templates, name), [item], name)
    }
  }
})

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
    assert.ok(
      specs[s.module.host].inputs.some(
        (p) => p.id === kind && p.module && p.required === (kind === 'prompts'),
      ),
    )
    for (const key of s.module.fields) {
      const parent = specs[s.module.host].module
      if (parent) assert.ok(parent.fields.includes(key))
      else {
        const applicable = Object.values(offline.catalogs).filter((c) => c.fields[key])
        assert.ok(applicable.length > 0, key)
        for (const c of applicable)
          assert.equal(c.fields[key].owner, s.module.host === 'new_lora' ? 'adapter' : s.module.host, key)
      }
      const pair = s.module.host + ' / ' + key
      assert.ok(!seen.has(pair))
      seen.add(pair)
    }
  }
  assert.equal(Object.values(specs).filter((s) => s.module).length, 31)
  assert.equal(availableTemplates([]).length, 5)
  assert.equal(availableTemplates(['training_sinks', 'prompt_sizes']).length, 7)
  assert.equal(availableTemplates(offline.capabilities.features).length, 27)
})

test('only offer model templates that the connected service can execute', () => {
  const features = offline.capabilities.features
  const old = availableTemplates(features.filter((f) => f !== 'warmup_ratio'))
  assert.ok(old.every((t) => !t.requires?.includes('warmup_ratio')))
  assert.ok(!old.some((t) => t.start?.variant && t.start.purpose === '常规训练'))
  assert.equal(old.length, 24)
  const previous = availableTemplates(
    features.filter((f) => !['vae_encode_cpu', 'vram_budget'].includes(f)),
  )
  assert.equal(previous.length, 26)
  assert.equal(previous.filter((t) => t.baseRecipe).length, 4)
  assert.ok(!previous.some((t) => t.title === 'MOSS · 512 试训'))
  const earlier = availableTemplates(features.filter((f) => f !== 'low_vram'))
  assert.ok(earlier.every((t) => !/512 试训/.test(t.title)))
  const names = availableTemplates(features, { 'krea2/lora': {}, 'anima/lokr': {} }).map((t) => t.title)
  assert.equal(names.length, 4)
  assert.ok(names.some((name) => name.startsWith('Krea 2')))
  assert.ok(names.includes('数据处理与预览'))
  assert.ok(
    !availableTemplates(features, { 'moss_image_base/lora': {} }).some((t) => t.create === compareTemplate),
  )
})

test('all compact inputs split into editable nodes and restore without discarded values or exports of drafts', () => {
  const template = templates.find((t) => t.title === 'MOSS · 训练中采样')!.create()
  const base = readWorkflow(JSON.stringify(merge(template, node(template, 'sample')!)))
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
  assert.equal(expanded.nodes.length, base.nodes.length + 25)
  for (const n of sent.nodes) {
    assert.ok(!n.inactive && !n.drafts)
    for (const p of parts(sent, n)) {
      if (n.kind === 'precision' || n.kind === 'schedule') {
        assert.ok(n.kind === 'precision' ? ['kernels', 'dtypes'].includes(p.kind) : p.kind === 'warmup')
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

test('precision and schedule subnodes retain active values and drafts across split and merge', () => {
  const base = templates.find((t) => t.title === 'MOSS · 训练中采样')!.create()
  const opt = node(base, 'optimizer')!,
    runtime = node(base, 'runtime')!
  Object.assign(opt.params, {
    'training.warmup_ratio': 0.15,
    'training.warmup_start_ratio': 0.3,
    'training.lr_cycles': 3,
    'training.schedule': 'cosine_restarts',
    'training.hold_steps': 4,
    'training.weight_decay': 0.07,
    'training.max_grad_norm': 2,
  })
  delete opt.params['training.warmup_steps']
  opt.inactive = { 'training.warmup_steps': 9, 'training.lr_power': 2 }
  Object.assign(runtime.params, {
    'training.precision': 'bf16',
    'training.adapter_precision': 'fp32',
    'runtime.base_storage': 'int8',
  })
  let w = split(split(split(base, opt, 'schedule'), opt, 'update_limits'), runtime, 'precision')
  const schedule = w.nodes.find((n) => n.kind === 'schedule')!
  const precision = w.nodes.find((n) => n.kind === 'precision')!
  w = split(split(w, schedule, 'warmup'), precision, 'dtypes')
  const sent = exchange(w, version)
  for (const host of [opt, runtime]) assert.deepEqual(effective(sent, node(sent, host.id)!), host.params)
  assert.deepEqual(sent.nodes.find((n) => n.kind === 'warmup')!.params, {
    'training.warmup_ratio': 0.15,
    'training.warmup_start_ratio': 0.3,
  })
  assert.deepEqual(sent.nodes.find((n) => n.kind === 'update_limits')!.params, {
    'training.weight_decay': 0.07,
    'training.max_grad_norm': 2,
  })
  assert.equal(sent.nodes.find((n) => n.kind === 'dtypes')!.params['training.adapter_precision'], 'fp32')
  assert.throws(() => merge(w, opt, 'schedule'), /合并下一级/)
  for (const host of [precision, schedule, runtime, opt]) w = merge(w, node(w, host.id)!)
  assert.deepEqual(JSON.parse(JSON.stringify(w)), JSON.parse(JSON.stringify(base)))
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
  w.edges.push(link('train', 'sample', 'sample'))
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
