import assert from 'node:assert/strict'
import test from 'node:test'
import { connect, link, newBlock, offline } from '../src/flow/graph.ts'
import { templates } from '../src/flow/templates.ts'
import { expandParts, mergeParts, effective, inlineParams } from '../src/flow/modules.ts'
import { inherited, selectionValues } from '../src/flow/groupValues.ts'
import { exchange } from '../src/flow/documents.ts'
import { layerPlan, stateSize, parentAdapters } from '../src/flow/layerPlan.ts'
import { hints } from '../src/flow/hints.ts'

const specs = offline.capabilities.nodes

test('MOSS counts agree with both full model fixtures and include each shared projection once', () => {
  const speed = templates.find((t) => t.title.includes('INT8 测速'))!.create()
  const single = speed.nodes.find((n) => n.kind === 'adapter')!
  assert.deepEqual(layerPlan(speed, single), { count: 192, parameters: 56623104 })
  assert.deepEqual(stateSize(speed, single, 56623104), [864])
  const legacy = structuredClone(offline)
  legacy.catalogs['moss_image_base/lora'].fields['training.optimizer'].default = 'adamw'
  assert.deepEqual(stateSize(speed, single, 56623104, legacy), [1080])
  const w = templates.find((t) => t.title.startsWith('分组 LoRA'))!.create()
  const host = w.nodes.find((n) => n.kind === 'new_lora')!
  const attn = w.nodes.find((n) => n.id === 'attention')!
  const ffn = w.nodes.find((n) => n.id === 'ffn')!
  assert.deepEqual(parentAdapters(w, attn), [host])
  assert.deepEqual(layerPlan(w, host), { count: 252, parameters: 26836992 })
  attn.params['lora.blocks'] = [10, 11, 35, 41]
  ffn.params['lora.blocks'] = [35, 41]
  host.params['lora.mod_rank'] = 4
  assert.deepEqual(layerPlan(w, host), { count: 21, parameters: 2150400 })
  ffn.params['lora.targets'] = 'qv'
  const warning = '第 1 组和第 2 组重复选择第 35 层的 q'
  assert.equal(layerPlan(w, host)?.conflict, warning)
  assert.ok(hints(w, host, specs.new_lora, {}).some((i) => i.message === warning && i.port === 'group'))
  ffn.params['lora.targets'] = 'custom'
  ffn.params['lora.projections'] = []
  assert.equal(layerPlan(w, host), undefined)
  ffn.params['lora.targets'] = 'constructor'
  assert.equal(layerPlan(w, host), undefined)
})
test('shared adapter state accounts for different optimizers and only device EMA', () => {
  const w = templates.find((t) => t.title.startsWith('分组 LoRA'))!.create()
  const host = w.nodes.find((n) => n.kind === 'new_lora')!
  const args = newBlock('optimizer', 0, 0, { 'training.optimizer': 'muon' }, 'muon')
  const train = newBlock('train', 0, 0, { 'training.ema_window': 0.2 }, 'other')
  w.nodes.push(args, train)
  w.edges.push(link(host.id, train.id, 'adapted'), link(args.id, train.id, 'optimizer'))
  assert.deepEqual(stateSize(w, host, 2 ** 20), [12])
  train.params['training.ema_device'] = 'device'
  assert.deepEqual(stateSize(w, host, 2 ** 20), [12, 16])
  args.params['training.optimizer'] = 'adamw'
  assert.deepEqual(stateSize(w, host, 2 ** 20), [12, 20])
})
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
