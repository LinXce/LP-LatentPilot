import test from 'node:test'
import assert from 'node:assert/strict'
import { example, readWorkflow } from '../src/flow/graph.ts'
import { encodeWorkflow, workflowBytes } from '../src/flow/workflowSize.ts'
import { decodePages, encodePages, makePage, modified } from '../src/flow/pages.ts'

test('dirty state follows edits and undo but not panning, zoom, selection or revision alone', () => {
  const flow = example()
  const page = makePage(flow)
  page.selected = []
  page.flow = { ...flow, revision: 8, view: { zoom: 0.45, x: 15, y: 26 } }
  assert.equal(modified(page), false)
  for (const change of [
    { name: 'test' },
    { engine: '0.4.0.dev18' },
    { nodes: flow.nodes.slice(1) },
    { edges: [] },
    { note: 'hi' },
    { target: '' },
  ]) {
    page.flow = { ...flow, ...change }
    assert.equal(modified(page), true)
    page.flow = { ...flow, revision: 9 }
    assert.equal(modified(page), false)
  }
})

test('restore only binds the active legacy draft to its own matching library entry', () => {
  const first = makePage(example(), { id: '0'.repeat(32), revision: 6 })
  const second = makePage({ ...first.flow, name: '备份' }, { id: '1'.repeat(32), revision: 3 })
  first.flow = { ...first.flow, name: '编辑过' }
  first.selected = ['model']
  first.undo.push(example())
  const raw = encodePages([first, second], second)
  const { pages, active } = decodePages(second.flow, raw)
  assert.equal(pages.length, 2)
  assert.equal(active, pages[1])
  assert.equal(active.key, second.key)
  assert.deepEqual(active.binding, second.binding)
  assert.equal(modified(active), false)
  assert.deepEqual(pages[0].flow, first.flow)
  assert.deepEqual(pages[0].selected, first.selected)
  assert.equal(pages[0].undo.length, 0)
  assert.equal(modified(pages[0]), true)
  assert.equal(decodePages(example(), raw).active.binding, undefined)
  assert.equal(decodePages({ ...second.flow, revision: 15 }, raw).active.binding, undefined)
  assert.equal(decodePages(first.flow, null).active.binding, undefined)
  assert.throws(() => decodePages(second.flow, raw.replace('1'.repeat(32), '0'.repeat(32))), /保存信息无效/)
})

test('draft and export use the import byte limit, compacting formatted JSON at the boundary', () => {
  const w = { ...example(), note: '' }
  const room = workflowBytes - Buffer.byteLength(JSON.stringify(w))
  w.note = '图'.repeat(Math.floor(room / 3)) + 'x'.repeat(room % 3)
  assert.ok(Buffer.byteLength(JSON.stringify(w, null, 2)) > workflowBytes)
  const exported = encodeWorkflow(w, true)
  assert.equal(Buffer.byteLength(exported), workflowBytes)
  assert.equal(readWorkflow(exported).note?.length, w.note.length)
  w.note += 'a'
  assert.throws(() => encodeWorkflow(w), /2 MiB/)
  assert.throws(() => encodeWorkflow(w, true), /2 MiB/)
  assert.throws(() => readWorkflow(JSON.stringify(w)), /2 MiB/)
})

test('inactive tabs are independently recoverable even if their combined size exceeds 2 MiB', () => {
  const active = makePage(example())
  const large = () => makePage({ ...example(), note: '图'.repeat(380000) })
  const tabs = [active, large(), large()]
  const encoded = encodePages(tabs, active)
  assert.ok(Buffer.byteLength(encoded) > workflowBytes)
  assert.equal(decodePages(active.flow, encoded).pages.length, 3)
  tabs[1].flow = { ...tabs[1].flow, note: '图'.repeat(700000) }
  assert.throws(() => encodePages(tabs, active), /2 MiB/)
})
