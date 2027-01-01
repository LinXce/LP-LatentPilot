import test from 'node:test'
import assert from 'node:assert/strict'
import contract from './contract-v1.json' with { type: 'json' }
import { applyPreset, fragment } from '../src/flow/presets.ts'
import { projectBundles, projectedItems, toggleBundle, wrapNodes } from '../src/flow/subflows.ts'
import { example, offline, newBlock, link, readWorkflow } from '../src/flow/graph.ts'
import { height, width } from '../src/flow/dimensions.ts'
import { effective } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import type { Params, Block } from '../src/flow/types.ts'

const specs = offline.capabilities.nodes
test('a bundled resume selector takes its own line above the path', () => {
  const w = example()
  w.nodes = wrapNodes(
    [newBlock('state', 0, 0, {}, 'state'), newBlock('weights', 310, 0, {}, 'weights')],
    new Set(['state', 'weights']),
    'resume',
    '训练起点',
    { state: ['resume.state', 'training.extra_steps'], weights: ['resume.weights'] },
  )
  w.edges = []
  const bundle = projectBundles(w, specs).groups.get('resume')!
  assert.equal(bundle.fieldCount, 3)
  assert.equal(bundle.rowCount, 5)
  assert.ok(height(bundle.proxy) - bundle.bodyTop >= 5 * 38 + 32)
})
const fields = offline.catalogs['moss_image_base/lora'].fields
const fixture = () => readWorkflow(JSON.stringify(contract.preset.payload))
test('API subflow keeps real node IDs, module ownership and serializable fields', () => {
  const w = fixture()
  const optimizer = w.nodes[0]
  assert.equal(effective(w, optimizer)['training.warmup_steps'], 30)
  assert.deepEqual(exchange(w, 'now').nodes, w.nodes)
  assert.deepEqual(
    fragment(w, w.nodes, w.name, offline, Object.fromEntries(w.nodes.map((n) => [n.id, n.bundle!.fields])))
      .edges,
    w.edges,
  )
  const before = JSON.stringify(w)
  const graph = projectBundles(w, specs)
  assert.equal(graph.members.size, 3)
  assert.equal(graph.groups.size, 1)
  assert.equal(projectBundles(w, specs, true).members.size, 0)
  const group = graph.groups.get('demo')!
  assert.equal(group.fieldCount, 3)
  assert.equal(group.outputs.length, 1)
  assert.equal(group.outputs[0].id, 'optimizer')
  assert.equal(group.inputs.length, 0)
  assert.equal(projectedItems(w.nodes, graph, new Map()).length, 1)
  const offset = new Map([[optimizer.id, { ...optimizer, x: 850, y: 40 }]])
  const proxy = projectedItems(w.nodes, graph, offset)[0]
  assert.equal(proxy.x, 250)
  assert.equal(proxy.y, 40)
  assert.equal(height(proxy), height(group.proxy))
  const nodes = toggleBundle(w.nodes, group.group, false)
  assert.equal(projectBundles({ ...w, nodes }, specs).groups.size, 0)
  assert.deepEqual(toggleBundle(nodes, group.group, true), w.nodes)
  assert.equal(JSON.stringify(w), before)
})
test('external pins, connected shared inputs and a mixed fanout keep their own endpoints', () => {
  const w = example()
  const keys = new Set(['model', 'adapter'])
  w.nodes = wrapNodes(w.nodes, keys, 'pair', '训练模型', { adapter: ['lora.rank'] })
  w.nodes.push(
    newBlock('value', 0, 0, { 'lora.alpha': 8 }, 'alpha'),
    newBlock('adapter', 0, 500, {}, 'other'),
  )
  w.edges.push(link('model', 'other', 'base'), link('alpha', 'adapter', 'value'))
  const graph = projectBundles(w, specs)
  const b = graph.groups.get('pair')!
  assert.equal(b.outputs.length, 2)
  assert.ok(b.inputs.some((p) => p.id === 'value' && p.connected))
  for (const p of [...b.inputs, ...b.outputs])
    assert.deepEqual(graph.point(p), {
      x: b.proxy.x + (p.side === 'in' ? 0 : width(b.proxy)),
      y: b.proxy.y + p.y,
    })
  assert.equal(graph.point({ side: 'in', node: 'adapter', id: 'base' }), undefined)
  const raw = JSON.parse(JSON.stringify(w))
  raw.nodes[0].bundle.fields = ['not a field']
  assert.throws(() => readWorkflow(JSON.stringify(raw)), /子工作流/)
})
test('portable fragments omit unselected links, external bindings, paths and historical drafts', () => {
  const w = example()
  const data = w.nodes.find((n) => n.id === 'subset')!
  data.params = { 'data.directory': '@one', 'data.recursive': true }
  data.inactive = { 'data.directory': '@inactive' }
  const model = w.nodes[0]
  model.params['model.search_dirs'] = ['@two']
  const result = fragment(w, [data, model], '共享设置', offline, {})
  assert.equal(result.target, '')
  assert.equal(result.edges.length, 0)
  assert.ok(!JSON.stringify(result).includes('@'))
  assert.equal(result.nodes[0].params['data.recursive'], true)
  assert.deepEqual(w.nodes[0].params['model.search_dirs'], ['@two'])
  const chain = fixture()
  chain.nodes[0].params['training.schedule'] = 'constant'
  const single = fragment(chain, [chain.nodes[0]], '优化器', offline, {})
  assert.equal(single.nodes[0].params['training.schedule'], undefined)
  assert.equal(single.nodes[0].bundle, undefined)
})
test('preset changes are atomic, switch units and preserve unrelated user settings', () => {
  const w = example()
  const apply = (n: Block, p: Params, bound: string[] = []) =>
    applyPreset(w, n, { ...n, params: p }, fields, new Set(bound), offline)
  const n = newBlock('train', 2, 4, { 'training.max_steps': 55, 'training.batch_size': 3 })
  const next = apply(n, { 'training.max_epochs': 20 })
  assert.equal(next.params['training.max_epochs'], 20)
  assert.equal(next.params['training.max_steps'], undefined)
  assert.equal(next.params['training.batch_size'], 3)
  assert.equal(n.params['training.max_steps'], 55)
  assert.throws(() => apply(n, { 'training.max_epochs': 4 }, ['training.max_steps']), /连线/)
  assert.throws(() => apply(n, { 'training.max_epochs': 4, 'training.max_steps': 1 }), /互斥/)
  assert.throws(() => apply(w.nodes[0], { 'components.base_model': 'anima' }), /切换/)
  assert.throws(() => apply(w.nodes[0], { 'model.root': '@private' }), /不支持/)
  const d = newBlock('dataset', 0, 0, { 'data.resolution': 768 })
  const mp = apply(d, { 'data.megapixels': 1.25 })
  assert.deepEqual(mp.params, { 'data.megapixels': 1.25 })
  assert.deepEqual(apply(mp, { 'data.resolution': 1024 }).params, { 'data.resolution': 1024 })
  const o = newBlock('optimizer', 0, 0, { 'training.warmup_steps': 40 })
  assert.deepEqual(apply(o, { 'training.warmup_ratio': 0.2 }).params, { 'training.warmup_ratio': 0.2 })
})
