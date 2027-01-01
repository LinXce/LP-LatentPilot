import assert from 'node:assert/strict'
import test from 'node:test'
import { templates, compareTemplate } from '../src/flow/templates'
import { users, isolate, targetFor } from '../src/flow/branches'
import {
  example,
  readWorkflow,
  node,
  offline,
  selection,
  upstream,
  link,
  newBlock,
} from '../src/flow/graph'
import { differences, exchange } from '../src/flow/documents'
import { acceptsField } from '../src/flow/modules'
import { hints } from '../src/flow/hints'
import { computeConflicts } from '../src/flow/conditional'
import type { Workflow } from '../src/flow/types'

test('All templates round-trip, bind no absolute path and have compatible pins', () => {
  for (const t of templates) {
    const w = t.create()
    assert.equal(w.name, t.title)
    assert.deepEqual(readWorkflow(JSON.stringify(w)), w)
    for (const e of w.edges) {
      const a = offline.capabilities.nodes[node(w, e.source)!.kind]
      const b = offline.capabilities.nodes[node(w, e.target)!.kind]
      assert.ok(a.outputs.some((o) => o.id === e.out))
      assert.ok(b.inputs.some((i) => i.id === e.port && i.types.includes(e.out)))
    }
    for (const n of w.nodes) {
      const f = offline.catalogs[selection(w, n).join('/')].fields
      for (const k in n.params) {
        assert.ok(acceptsField(n.kind, k, f[k].owner, offline.capabilities.nodes[n.kind]))
        assert.ok(!f[k].path)
      }
      const hint = hints(w, n, offline.capabilities.nodes[n.kind], f)
      assert.ok(!hint.some((h) => !h.field), JSON.stringify(hint))
    }
  }
})
test('isolating one shared ordered subset leaves the second target unchanged', () => {
  const w = compareTemplate()
  w.nodes.push(newBlock('subset', 30, 20, {}, 'other'))
  w.edges.unshift(link('other', 'dataset', 'subset'))
  node(w, 'dataset')!.subset_keys = { subset: ['weight'], other: ['directory'] }
  const before = structuredClone(w)
  assert.equal(users(w, 'subset').length, 2)
  assert.equal(targetFor(w, node(w, 'output-b')), 'train-b')
  assert.deepEqual(selection(w, node(w, 'output-b')), ['moss_image_base', 'lokr'])
  const fork = isolate(w, 'subset')
  const next: Workflow = { ...w, edges: fork.edges, nodes: fork.nodes }
  assert.deepEqual(w, before)
  assert.deepEqual(differences(w, next, 'train-b'), [])
  const group = next.nodes.find((n) => n.kind === 'dataset' && n.id !== 'dataset')!
  assert.ok(upstream(next).has(group.id) && upstream(next).has(fork.selected))
  assert.ok(!upstream(next).has('dataset') && !upstream(next).has('subset'))
  assert.deepEqual(
    next.edges.filter((e) => e.target === group.id).map((e) => e.source),
    ['other', fork.selected],
  )
  assert.deepEqual(group.subset_keys?.[fork.selected], ['weight'])
  assert.equal(users(next, 'other').length, 2)
  assert.equal(users(next, 'subset').length, 1)
  assert.throws(() => isolate(w, 'train-a'))
})
test('only private paths rewired, clone all required shared hops', () => {
  const w = compareTemplate()
  const forks = isolate(w, 'model')
  assert.equal(forks.nodes.length, w.nodes.length + 1)
  assert.equal(forks.edges.find((e) => e.target === 'adapter-a')?.source, forks.selected)
  assert.equal(forks.edges.find((e) => e.target === 'adapter-b')?.source, 'model')
})
test('layout, groups, alternate drafts, unused nodes and observation do not change the train branch', () => {
  const w = example()
  node(w, 'adapter')!.drafts = { lokr: { 'lokr.factor': 4 } }
  node(w, 'train')!.inactive = { 'training.max_steps': 70 }
  const next = exchange(w, '0.3.0')
  assert.equal(next.engine, '0.3.0')
  assert.ok(!JSON.stringify(next).includes('lokr.factor'))
  assert.ok(!JSON.stringify(next).includes('inactive'))
  const changed = structuredClone(next)
  Object.assign(node(changed, 'adapter')!, { label: 'new', group: 'g', x: 135 })
  changed.nodes.push(newBlock('chart', 1, 1, {}, 'chart'))
  changed.edges.push(link('train', 'chart', 'metrics'))
  assert.equal(differences(w, changed, 'train').length, 0)
  node(changed, 'adapter')!.params['lora.alpha'] = 32
  assert.equal(differences(w, changed, 'train').length, 1)
})
test('invalid historical and subset metadata never become editable fields', () => {
  const w = example()
  const corrupt = (x: object) =>
    readWorkflow(
      JSON.stringify({ ...w, nodes: w.nodes.map((n) => (n.id === 'dataset' ? { ...n, ...x } : n)) }),
    )
  assert.throws(() => corrupt({ origin: { run_id: 12 } }))
  assert.throws(() => corrupt({ subset_keys: { a: 'bad' } }))
})

test('sampling requires a prompt input and still reads legacy inline lists', () => {
  const w = example(),
    n = newBlock('sample', 0, 0)
  w.nodes.push(n)
  w.edges.push({ source: 'train', target: n.id, port: 'sample', out: 'sample' })
  const f = offline.catalogs[selection(w, n).join('/')].fields
  const warnings = () =>
    hints(w, n, offline.capabilities.nodes.sample, f).map((item) => item.field ?? item.port)
  assert.deepEqual(warnings(), ['prompts'])
  n.params = { 'sample.every_steps': 1 }
  assert.deepEqual(warnings(), ['prompts'])
  n.params = { 'sample.prompts': ['sky'], 'sample.at_end': false }
  assert.deepEqual(warnings(), ['sample.at_end'])
  n.params['sample.at_start'] = true
  assert.deepEqual(warnings(), [])
})

test('runtime modes honor the selected catalog and keep explicit choices on device changes', () => {
  for (const catalog of Object.values(offline.catalogs)) {
    const mode = catalog.fields['runtime.compute_mode']
    assert.equal(mode.owner, 'runtime')
    assert.equal(mode.default, 'deterministic')
    assert.deepEqual(mode.choices, ['deterministic', 'fast_bf16', 'fast_int8'])
    const defaults = computeConflicts(catalog, {})
    if (catalog.base_model === 'anima') {
      assert.match(defaults.get('fast_int8')!.join(' '), /INT8/)
      assert.equal(computeConflicts(catalog, { 'runtime.base_storage': 'int8' }).size, 0)
    } else assert.equal(defaults.size, 0)
    const selected = { 'runtime.compute_mode': 'fast_int8', 'runtime.device': 'cpu' }
    const blocked = computeConflicts(catalog, selected)
    assert.equal(blocked.has('deterministic'), false)
    for (const fast of ['fast_bf16', 'fast_int8']) {
      assert.match(blocked.get(fast)!.join(' '), /CUDA/)
      assert.match(computeConflicts(catalog, { 'training.precision': 'fp32' }).get(fast)!.join(' '), /BF16/)
    }
    assert.equal(selected['runtime.compute_mode'], 'fast_int8')
  }
})
