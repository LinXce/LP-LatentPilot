import test from 'node:test'
import assert from 'node:assert/strict'
import { example, offline, newBlock, connect, readWorkflow, selection } from '../src/flow/graph.ts'
import { effective, expandParts } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import { parseLayers, ranges, estimateLoRA, presets } from '../src/flow/layers.ts'
import { templates } from '../src/flow/templates.ts'
const specs = offline.capabilities.nodes
test('non-contiguous and individual layer choices match the 42-block MOSS reference', () => {
  assert.deepEqual(parseLayers('0-2,5，8–9 41'), [0, 1, 2, 5, 8, 9, 41])
  assert.equal(ranges([1, 0, 2, 5, 8, 9, 41]), '0-2,5,8-9,41')
  for (const bad of ['0-42', '5-2', '1,0-2', '1.1', '-1', 'all', 'NaN'])
    assert.throws(() => parseLayers(bad))
  assert.deepEqual(
    ['all', 'attention', 'ffn', 'qv'].map((k) => estimateLoRA(32, presets[k], 32)),
    [56623104, 25165824, 31457280, 12582912],
  )
  const w = templates.find((t) => t.title.startsWith('新建 LoRA'))!.create()
  assert.equal(selection(w)[1], 'lora')
  assert.equal(effective(w, w.nodes[1])['lora.targets'], 'attention')
})
test('shared parameters bind by key, move on split and leave local drafts untouched', () => {
  const w = example(),
    host = w.nodes.find((n) => n.id === w.target)!
  host.params['training.batch_size'] = 2
  const src = newBlock('value', 0, 0, { 'training.batch_size': 4 })
  w.nodes.push(src)
  const from = { node: src.id, side: 'out' as const, id: 'value' },
    to = { node: host.id, side: 'in' as const, id: 'value' }
  assert.throws(() => connect(w, from, { ...to, node: 'dataset' }, specs))
  const wired = { ...w, edges: connect(w, from, to, specs) }
  assert.equal(effective(wired, host)['training.batch_size'], 4)
  const expanded = { ...wired, ...expandParts(wired, host, specs, 'batch') }
  assert.equal(effective(expanded, host)['training.batch_size'], 4)
  const sent = readWorkflow(JSON.stringify(exchange(expanded, 'test')))
  assert.equal(
    effective(
      sent,
      sent.nodes.find((n) => n.id === host.id)!,
    )['training.batch_size'],
    4,
  )
  for (const n of sent.nodes) if (n.kind !== 'value') assert.ok(!('training.batch_size' in n.params))
  assert.equal(effective(w, host)['training.batch_size'], 2)
  const second = newBlock('value', 100, 0, { 'training.batch_size': 1 })
  assert.throws(() =>
    connect({ ...wired, nodes: [...wired.nodes, second] }, { ...from, node: second.id }, to, specs),
  )
})
