import assert from 'node:assert/strict'
import test from 'node:test'
import { example, newBlock, offline, selection, upstream, link, node } from '../src/flow/graph.ts'
import { expandParts } from '../src/flow/modules.ts'
import { templates, compareTemplate } from '../src/flow/templates.ts'
import { reviewBranch, fieldOwner } from '../src/flow/preparation.ts'
import type { Workflow } from '../src/flow/types.ts'

const specs = offline.capabilities.nodes
function review(w: Workflow, id: string) {
  return reviewBranch(w, id, specs, (n) => offline.catalogs[selection(w, n).join('/')].fields)
}
test('each training or preview target reviews only its own inputs, leaving drafts intact', () => {
  for (const t of templates) {
    const w = t.create()
    const before = JSON.stringify(w)
    for (const target of w.nodes.filter((n) => ['train', 'preview'].includes(n.kind))) {
      const rows = review(w, target.id)
      assert.deepEqual(new Set(rows.map((r) => r.node.id)), upstream(w, target.id), t.title)
      assert.equal(new Set(rows.map((r) => r.title)).size, rows.length, t.title)
    }
    assert.equal(JSON.stringify(w), before)
  }
  const w = compareTemplate()
  assert.deepEqual(
    review(w, 'train-b')
      .filter((r) => r.path)
      .map((r) => r.node.id),
    ['model', 'subset', 'output-b'],
  )
  assert.deepEqual(review(w, 'model'), [])
  assert.deepEqual(review(w, 'missing'), [])
})
test('missing resources and invalid parameters are scoped to the active branch', () => {
  const w = example()
  w.nodes.push(newBlock('subset', 0, 0, {}, 'isolated'))
  node(w, 'train')!.params['training.batch_size'] = 0
  const rows = review(w, 'train')
  assert.deepEqual(
    rows.filter((r) => r.issues.length).map((r) => r.node.id),
    ['model', 'subset', 'output', 'train'],
  )
  assert.equal(rows.find((r) => r.node.id === 'train')!.issues[0].field, 'training.batch_size')
  const old = example()
  node(old, 'subset')!.version++
  const unsupported = review(old, 'train').find((r) => r.node.kind === 'subset')!
  assert.equal(unsupported.path, undefined)
  assert.match(unsupported.issues[0].message, /未知节点/)
})
test('split and linked settings point all the way to their effective source', () => {
  const w = example()
  const host = node(w, 'train')!
  const key = 'training.batch_size'
  host.params[key] = 2
  assert.equal(fieldOwner(w, host, key, specs), host)
  const provider = newBlock('value', 0, 0, { [key]: 4 }, 'shared')
  const wired = {
    ...w,
    nodes: [...w.nodes, provider],
    edges: [...w.edges, link(provider.id, host.id, 'value')],
  }
  assert.equal(fieldOwner(wired, host, key, specs).id, provider.id)
  const expanded = { ...wired, ...expandParts(wired, host, specs, 'batch') }
  assert.equal(fieldOwner(expanded, host, key, specs).id, provider.id)
  assert.equal(fieldOwner(expanded, host, 'training.gradient_accumulation_steps', specs).kind, 'batch')
  assert.equal(host.params[key], 2)
})
