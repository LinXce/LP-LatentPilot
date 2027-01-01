import assert from 'node:assert/strict'
import test from 'node:test'
import { connect, link, newBlock, offline } from '../src/flow/graph.ts'
import { templates } from '../src/flow/templates.ts'
import { expandParts, mergeParts, effective, inlineParams } from '../src/flow/modules.ts'
import { inherited, selectionValues } from '../src/flow/groupValues.ts'
import { exchange } from '../src/flow/documents.ts'

const specs = offline.capabilities.nodes
test('group scopes hide only the compact draft and can consume detached selectors', () => {
  const w = templates.find((t) => t.title.startsWith('分组 LoRA'))!.create()
  const host = w.nodes.find((n) => n.kind === 'new_lora')!
  const attn = w.nodes.find((n) => n.id === 'attention')!
  host.params['lora.blocks'] = [0, 1]
  assert.equal(inlineParams(w, host)['lora.blocks'], undefined)
  assert.equal(effective(w, host)['lora.blocks'], undefined)
  assert.equal(exchange(w, 'test').nodes.find((n) => n.id === host.id)!.params['lora.blocks'], undefined)
  const simple = { ...w, edges: w.edges.filter((e) => e.port !== 'group') }
  assert.deepEqual(inlineParams(simple, host)['lora.blocks'], [0, 1])
  assert.throws(() => expandParts(w, host, specs, 'layers'), /没有可拆分/)
  const split = { ...w, ...expandParts(w, attn, specs, 'layers') }
  assert.equal(effective(split, attn)['lora.targets'], 'attention')
  const layers = split.nodes.find((n) => n.kind === 'layers')!
  assert.throws(
    () =>
      connect(
        split,
        { node: layers.id, side: 'out', id: 'layers' },
        { node: host.id, side: 'in', id: 'layers' },
        specs,
      ),
    /分层训练策略/,
  )
  assert.equal(selectionValues(split, layers)['lora.rank'], 16)
  const merged = mergeParts(split, attn, specs, 'layers')
  assert.equal(merged.nodes.find((n) => n.id === 'attention')!.params['lora.targets'], 'attention')
})
test('inherited ranks and rates follow shared recipients without guessing a single default', () => {
  const w = templates.find((t) => t.title.startsWith('分组 LoRA'))!.create()
  const a = w.nodes.find((n) => n.id === 'attention')!
  delete a.params['lora.rank']
  const second = newBlock('new_lora', 0, 0, { 'lora.rank': 32 })
  const opt = newBlock('optimizer', 0, 0, { 'training.learning_rate': 0.000035 })
  const other = newBlock('train', 0, 0)
  w.nodes.push(second, opt, other)
  w.edges.push(
    link(a.id, second.id, 'group'),
    link(second.id, other.id, 'adapted'),
    link(opt.id, other.id, 'optimizer'),
  )
  assert.deepEqual(inherited(w, a, 'lora.rank'), [16, 32])
  assert.deepEqual(inherited(w, a, 'training.learning_rate'), [0.0001, 0.000035])
  assert.equal(selectionValues(w, a)['lora.rank'], undefined)
})
