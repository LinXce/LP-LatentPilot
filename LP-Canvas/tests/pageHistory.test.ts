import test from 'node:test'
import assert from 'node:assert/strict'
import { example, newBlock, offline } from '../src/flow/graph.ts'
import { bindHistory, historyLimit, recordEdit, stepHistory } from '../src/flow/pageHistory.ts'
import { makePage, modified } from '../src/flow/pages.ts'
import { graphLimits } from '../src/flow/workflowSize.ts'

test('history belongs to one tab, preserves saved references and always advances revision', () => {
  const initial = example()
  const page = makePage(initial)
  const other = makePage(initial)
  const change = recordEdit(page, initial, { name: 'A', revision: 88 })!
  assert.equal(change.revision, initial.revision + 1)
  assert.equal(page.undo[0], initial)
  assert.equal(stepHistory(other, initial, true), undefined)
  other.flow = recordEdit(other, initial, { name: 'B' })!
  page.flow = stepHistory(page, change, true)!
  assert.equal(page.flow.revision, initial.revision + 2)
  assert.equal(modified(page), false)
  assert.equal(page.redo[0], change)
  assert.equal(other.undo.length, 1)
  assert.equal(other.redo.length, 0)
  const redo = stepHistory(page, page.flow, false)!
  assert.equal(redo.name, 'A')
  assert.equal(redo.revision, initial.revision + 3)
  assert.equal(other.flow.name, 'B')
})

test('edits only choose a replacement training target when the choice is unambiguous', () => {
  const page = makePage(example())
  const extra = newBlock('train', 0, 0, {}, 'other')
  const nodes = [...page.flow.nodes, extra]
  const multiple = recordEdit(page, page.flow, { nodes })!
  assert.equal(multiple.target, 'train')
  const missing = recordEdit(page, multiple, { target: 'missing' })!
  assert.equal(missing.target, '')
  assert.equal(recordEdit(page, missing, { nodes: [extra] })!.target, 'other')
  assert.equal(recordEdit(page, multiple, { nodes: [] })!.target, '')
})

test('the history limit and graph capacity protect existing undo and redo entries', () => {
  assert.equal(graphLimits.nodes, offline.capabilities.limits.nodes)
  assert.equal(graphLimits.edges, offline.capabilities.limits.edges)
  const page = makePage(example())
  for (let i = 0; i <= historyLimit; i++) page.flow = recordEdit(page, page.flow, { note: String(i) })!
  assert.equal(page.undo.length, historyLimit)
  assert.equal(page.undo[0].note, '0')
  const current = stepHistory(page, page.flow, true)!
  const undo = page.undo.length
  const { nodes, edges } = graphLimits
  assert.equal(recordEdit(page, current, { nodes: Array(nodes + 1).fill(current.nodes[0]) }), undefined)
  assert.equal(recordEdit(page, current, { edges: Array(edges + 1).fill(current.edges[0]) }), undefined)
  assert.equal(page.undo.length, undo)
  assert.equal(page.redo[0], page.flow)
  assert.ok(
    recordEdit(page, current, {
      nodes: Array(nodes).fill(current.nodes[0]),
      edges: Array(edges).fill(current.edges[0]),
    }),
  )
  assert.equal(page.redo.length, 0)
})

test('late save rebinds both history directions without replacing newer edits or engine choices', () => {
  const submitted = example()
  const page = makePage(submitted)
  const stored = { ...submitted, id: 'permanent', name: 'saved copy', engine: '2', canvas: 'new' }
  page.flow = { ...submitted, name: 'newer name', engine: '1', note: 'local' }
  page.undo.push(submitted)
  page.redo.push({ ...submitted, name: 'other name', engine: '3' })
  const oldUndo = page.undo
  const oldRedo = page.redo
  const binding = { id: 'library', revision: 7 }
  const next = bindHistory(page, submitted.name, binding, stored)
  assert.equal(next, page.flow)
  assert.deepEqual(page.binding, binding)
  assert.equal(page.undo, oldUndo)
  assert.equal(page.redo, oldRedo)
  assert.equal(next.id, stored.id)
  assert.equal(next.canvas, stored.canvas)
  assert.equal(next.name, 'newer name')
  assert.equal(next.engine, '1')
  assert.equal(next.note, 'local')
  assert.deepEqual(page.undo[0], { ...submitted, id: stored.id, name: stored.name, engine: '2' })
  assert.deepEqual(page.redo[0], { ...submitted, id: stored.id, name: 'other name', engine: '3' })
  assert.equal(stepHistory(page, next, true)?.id, stored.id)
})
