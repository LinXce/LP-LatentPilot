import test from 'node:test'
import assert from 'node:assert/strict'
import { isolate, users } from '../src/flow/branches.ts'
import { differences, exchange } from '../src/flow/documents.ts'
import {
  connect,
  example,
  link,
  newBlock,
  node,
  offline,
  readWorkflow,
  upstream,
} from '../src/flow/graph.ts'
import { hints } from '../src/flow/hints.ts'
import { engineFlow, isSaveLink } from '../src/flow/outputLinks.ts'
import { compareTemplate, templates } from '../src/flow/templates.ts'
import { width } from '../src/flow/dimensions.ts'
import { decodePages, modified } from '../src/flow/pages.ts'
import type { Workflow } from '../src/flow/types.ts'

const caps = offline.capabilities
const specs = caps.nodes
const fields = offline.catalogs['moss_image_base/lora'].fields
const output = (node: string) => ({ node, side: 'in' as const, id: 'output' })
const train = (node: string) => ({ node, side: 'out' as const, id: 'output' })
const notices = (w: Workflow) =>
  hints(w, node(w, w.target)!, specs.train, fields).filter((item) => item.port === 'output')

test('templates put one policy after each training task, separate from observers', () => {
  for (const template of templates) {
    const w = template.create()
    for (const task of w.nodes.filter((n) => n.kind === 'train')) {
      const edges = w.edges.filter((e) => isSaveLink(e) && e.source === task.id)
      assert.equal(edges.length, 1, template.title)
      const policy = node(w, edges[0].target)!
      assert.equal(policy.kind, 'output')
      assert.ok(policy.x > task.x + width(task), template.title)
      assert.ok(upstream(w, task.id).has(policy.id))
      assert.deepEqual(notices({ ...w, target: task.id }), [])
    }
  }
})

test('a replacement on either drag direction replaces only this task’s policy', () => {
  const w = compareTemplate()
  const absent = { ...w, edges: w.edges.filter((e) => e.source !== 'train-a' || !isSaveLink(e)) }
  assert.match(notices(absent)[0].message, /右侧.*保存与输出/)
  assert.throws(() => connect(w, train('train-a'), output('output-a'), specs), /已经相连/)
  const next = { ...w, edges: connect(w, output('output-b'), train('train-a'), specs) }
  assert.equal(next.edges.length, w.edges.length)
  assert.deepEqual(notices(next), [])
  assert.deepEqual(
    users(next, 'output-b').map((n) => n.id),
    ['train-a', 'train-b'],
  )
  assert.equal(users(next, 'output-a').length, 0)
  assert.ok(!upstream(next).has('train-b') && !upstream(next).has('chart-a'))
  assert.deepEqual(differences(w, next, 'train-b'), [])
  assert.ok(differences(w, next, 'train-a').length)
  const conflicting = { ...next, edges: [...next.edges, link('train-a', 'output-a', 'output')] }
  assert.match(notices(conflicting)[0].message, /只能连接一个/)
  const reset = { ...next, edges: connect(next, train('train-a'), output('output-a'), specs) }
  assert.deepEqual(differences(w, reset, 'train-a'), [])
})

test('isolating a shared save interval clones the selected policy and preserves the other task', () => {
  const work = compareTemplate()
  const interval = newBlock('value', 0, 0, { 'training.save_every': 7 }, 'interval')
  const w = {
    ...work,
    nodes: [...work.nodes, interval],
    edges: [
      ...connect(work, train('train-a'), output('output-b'), specs),
      link(interval.id, 'output-b', 'value'),
    ],
  }
  assert.equal(users(w, interval.id).length, 2)
  const fork = isolate(w, interval.id)
  const split = { ...w, nodes: fork.nodes, edges: fork.edges }
  const a = split.edges.find((e) => e.source === 'train-a' && isSaveLink(e))!
  assert.equal(node(split, a.target)?.kind, 'output')
  assert.notEqual(a.target, 'output-b')
  assert.ok(upstream(split).has(fork.selected) && !upstream(split).has(interval.id))
  assert.deepEqual(differences(w, split, 'train-b'), [])
})

test('v1 legacy links migrate once, retaining ids, settings and layout customizations', () => {
  const w = example()
  const config = node(w, 'output')!
  Object.assign(config, {
    x: 310,
    y: 452,
    params: { 'training.save_every': 7, 'output.name': 'legacy', 'output.parent': '@results' },
  })
  w.nodes.push(newBlock('chart', 1000, 110, {}, 'watch'))
  w.edges = [
    ...w.edges.filter((e) => !isSaveLink(e)),
    link('output', 'train', 'output'),
    link('train', 'watch', 'metrics'),
  ]
  w.view = { x: 0, y: 0, zoom: 0.9 }
  w.viewport = { w: 936, h: 750 }
  const opened = readWorkflow(JSON.stringify(w))
  assert.equal(opened.view, undefined)
  const { active } = decodePages(
    opened,
    JSON.stringify([{ id: w.id, revision: w.revision, dirty: false, edge: 'output:output:train:output' }]),
  )
  assert.equal(active.edge, 'train:output:output:output')
  assert.equal(modified(active), false)
  const policy = node(opened, 'output')!
  assert.deepEqual(policy.params, config.params)
  assert.ok(policy.x > node(w, 'train')!.x + width(node(w, 'train')!))
  assert.ok(policy.y > node(w, 'watch')!.y + 176)
  assert.deepEqual(readWorkflow(JSON.stringify(opened)), opened)
  assert.deepEqual(differences(w, opened, 'train'), [])
  assert.equal(exchange(opened, 'new').edges.find(isSaveLink)?.source, 'train')
  assert.equal(engineFlow(opened, caps), opened)
  const old = { ...caps, features: caps.features.filter((f) => f !== 'output_sink') }
  assert.deepEqual(engineFlow(opened, old).edges, w.edges)
  assert.equal(opened.edges.find(isSaveLink)?.target, 'output')
  config.group = 'custom'
  assert.deepEqual(node(readWorkflow(JSON.stringify(w)), 'output'), config)
  w.edges.push(link('train', 'output', 'output'))
  assert.throws(() => readWorkflow(JSON.stringify(w)), /重复连线/)
})
