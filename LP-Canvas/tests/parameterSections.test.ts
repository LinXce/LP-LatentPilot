import test from 'node:test'
import assert from 'node:assert/strict'
import { example, link, newBlock, offline } from '../src/flow/graph.ts'
import { parameterSections, optionalSettings, inputPosition } from '../src/flow/parameterSections.ts'
import { width, height } from '../src/flow/visual.ts'

const specs = offline.capabilities.nodes
test('all parameter owners have a section, including separated modules and shared values', () => {
  const w = example()
  const viewers = ['preview', 'chart', 'artifacts', 'gallery', 'statistics', 'plan_preview', 'comparison']
  w.nodes = Object.keys(specs).map((k) =>
    newBlock(k, 0, 0, k === 'value' ? { 'training.batch_size': 1 } : {}, k),
  )
  const sections = parameterSections(w, specs, '', false)
  assert.deepEqual(
    sections.map((s) => s.node.kind).sort(),
    Object.keys(specs)
      .filter((k) => !viewers.includes(k))
      .sort(),
  )
  assert.equal(sections.at(-1)?.name, 'Batch Size')
})
test('the selected training target limits edits and shared inputs are listed once in input order', () => {
  const w = example()
  w.nodes.push(
    newBlock('train', 0, 0, {}, 'other'),
    newBlock('subset', 0, 0, {}, 'next'),
    newBlock('adapter', 100, 40, {}, 'other-adapter'),
    newBlock('chart', 0, 0, {}, 'log'),
  )
  w.edges.unshift(link('next', 'dataset', 'subset'))
  w.edges.push(link('dataset', 'other', 'data'), link('other-adapter', 'other', 'adapted'))
  const local = parameterSections(w, specs, w.target, false)
  assert.deepEqual(
    local.map((e) => e.node.id),
    ['model', 'adapter', 'next', 'subset', 'dataset', 'train', 'output'],
  )
  assert.deepEqual(
    local.filter((n) => n.shared === 2).map((n) => n.node.id),
    ['next', 'subset', 'dataset'],
  )
  assert.deepEqual(
    local.filter((n) => n.node.kind === 'subset').map((n) => n.name),
    ['数据集 1', '数据集 2'],
  )
  const all = parameterSections(w, specs, w.target, true)
  assert.deepEqual(
    all.filter((n) => n.inactive).map((n) => n.node.id),
    ['other-adapter', 'other'],
  )
  assert.equal(all.filter((n) => n.node.id === 'dataset').length, 1)
})
test('new optional settings follow the chosen task without replacing wires or moving prior nodes', () => {
  let w = example()
  const task = w.nodes.find((n) => n.kind === 'train')!
  const before = structuredClone(w)
  assert.deepEqual(optionalSettings(w, specs, task), ['optimizer', 'runtime', 'sample', 'checkpoint'])
  assert.deepEqual(optionalSettings(w, specs), [])
  assert.deepEqual(optionalSettings(w, specs, { ...task, version: 98 }), [])
  for (const k of ['runtime', 'optimizer', 'sample', 'checkpoint']) {
    const { x, y } = inputPosition(w, task, k)
    const n = newBlock(k, x, y, {}, k)
    const downstream = ['sample', 'checkpoint'].includes(k)
    assert.ok(downstream ? x > task.x + width(task) : x + width(n) < task.x)
    assert.ok(
      w.nodes.every(
        (m) => m.x + width(m) <= x || x + width(n) <= m.x || m.y + height(m) <= y || y + height(n) <= m.y,
      ),
    )
    w = {
      ...w,
      nodes: [...w.nodes, n],
      edges: [...w.edges, downstream ? link(task.id, n.id, k) : link(n.id, task.id, k)],
    }
    assert.ok(!optionalSettings(w, specs, task).includes(k))
  }
  assert.deepEqual(w.nodes.slice(0, before.nodes.length), before.nodes)
  assert.deepEqual(w.edges.slice(0, before.edges.length), before.edges)
  assert.deepEqual(optionalSettings(w, specs, task), [])
})
