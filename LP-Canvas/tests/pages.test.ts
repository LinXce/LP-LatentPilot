import test from 'node:test'
import assert from 'node:assert/strict'
import { example } from '../src/flow/graph.ts'
import { decodePages, encodePages, makePage, modified } from '../src/flow/pages.ts'

test('dirty state follows edits and undo but not panning, zoom, selection or revision alone', () => {
  const flow = example()
  const page = makePage(flow)
  page.selected = []
  page.flow = { ...flow, revision: 8, view: { zoom: 0.45, x: 15, y: 26 } }
  assert.equal(modified(page), false)
  for (const change of [
    { name: 'test' },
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
