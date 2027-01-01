import assert from 'node:assert/strict'
import test from 'node:test'
import { example, link, modelKey, newBlock, node, readWorkflow } from '../src/flow/graph.ts'
import { layerPlan } from '../src/flow/layerPlan.ts'
import { exchange } from '../src/flow/documents.ts'
import { changeModel } from '../src/flow/modelSwitch.ts'
import { fallback, selectionValues } from '../src/flow/groupValues.ts'
import {
  rankBudget,
  allocateRanks,
  currentRanks,
  rankLimits,
  rankTable,
  rankKey,
  distributions,
  type Distribution,
} from '../src/flow/rankBudget.ts'

test('budget uses actual projection dimensions, preserves gaps and round-trips through the workflow', () => {
  for (const base of ['moss_image_base', 'moss_image_sft', 'anima', 'krea2']) {
    const w = example()
    node(w, 'model')!.params[modelKey] = base
    const host = node(w, 'adapter')!
    Object.assign(host.params, {
      'lora.rank': 32,
      'lora.alpha': 128,
      'lora.blocks': [1, 3, 19, 20],
      'lora.dora': true,
    })
    if (base.startsWith('moss')) host.params['lora.mod_rank'] = 4
    const plan = rankBudget(w, host)!
    assert.equal(plan.layout.id, base)
    assert.ok(plan.fixed > 0)
    assert.equal(rankLimits(plan, currentRanks(plan)).min, plan.total)
    const before = structuredClone(w)
    const budget = Math.floor(plan.total * 0.6)
    const values = allocateRanks(plan, budget, 'late', { 3: 16 })
    assert.ok(values[1] < values[20])
    assert.equal(values[3], 16)
    assert.deepEqual(w, before)
    host.params[rankKey] = rankTable(plan, values)
    assert.equal(host.params[rankKey][0], 0)
    const loaded = readWorkflow(JSON.stringify(exchange(w, '0.5.1')))
    const next = node(loaded, 'adapter')!
    assert.deepEqual(next.params['lora.blocks'], [1, 3, 19, 20])
    assert.deepEqual(next.params[rankKey], host.params[rankKey])
    assert.equal(next.params['lora.alpha'], 128)
    assert.equal(layerPlan(loaded, next)?.parameters, rankLimits(plan, values).min)
    assert.ok(layerPlan(loaded, next)!.parameters <= budget)
  }
})

test('manual group ranks stay fixed, even on the same block as an inherited group', () => {
  const w = example()
  const host = node(w, 'adapter')!
  host.kind = 'new_lora'
  host.params = { 'lora.rank': 16, 'lora.block_ranks': [12, 6, 3, 4] }
  w.nodes.push(
    newBlock('layer_group', 0, 0, { 'lora.targets': 'attention', 'lora.blocks': [0, 1] }, 'attn'),
    newBlock('layer_group', 0, 0, { 'lora.targets': 'ffn', 'lora.blocks': [0, 2], 'lora.rank': 7 }, 'ffn'),
  )
  w.edges.push(link('attn', host.id, 'group'), link('ffn', host.id, 'group'))
  const plan = rankBudget(w, host)!
  const attention = node(w, 'attn')!
  assert.equal(fallback(w, attention, 'lora.rank'), '继承 6–12')
  assert.deepEqual(selectionValues(w, attention)[rankKey], [12, 6, 3, 4])
  assert.equal(selectionValues(w, node(w, 'ffn')!)[rankKey], undefined)
  attention.params['lora.blocks'] = [1]
  assert.equal(fallback(w, attention, 'lora.rank'), '继承 6')
  attention.params['lora.blocks'] = [0, 1]
  assert.deepEqual(currentRanks(plan), { 0: 12, 1: 6 })
  assert.equal(plan.fixed, 2 * 7 * (3072 + 16384 + 8192 + 3072))
  assert.deepEqual(
    plan.layers.map((r) => r.fixedRanks),
    [[7], [], [7]],
  )
  const table = rankTable(plan, allocateRanks(plan, plan.total, 'equal', {}))
  assert.deepEqual(table, [9, 9, 3, 4])
  host.params[rankKey] = table
  assert.equal(layerPlan(w, host)?.parameters, plan.total)
  const moved = changeModel(w, node(w, 'model')!, 'anima')
  assert.equal(moved.find((n) => n.id === host.id)!.params[rankKey], undefined)
  const returned = changeModel(
    { ...w, nodes: moved },
    moved.find((n) => n.kind === 'model')!,
    'moss_image_base',
  )
  assert.deepEqual(returned.find((n) => n.id === host.id)!.params[rankKey], table)
})

test('integer allocation saturates under the cap, rejects invalid pins and never exceeds a valid budget', () => {
  const w = example(),
    host = node(w, 'adapter')!
  const plan = rankBudget(w, host)!
  const limits = rankLimits(plan, { 0: 9 })
  for (const mode of Object.keys(distributions) as Distribution[]) {
    for (const cap of [limits.min, limits.min + 37511, plan.total, limits.max - 17, limits.max * 2]) {
      const ranks = allocateRanks(plan, cap, mode, { 0: 9 })
      assert.equal(ranks[0], 9)
      const used = rankLimits(plan, ranks).min
      assert.ok(used <= cap)
      assert.ok(plan.variable.every((r) => ranks[r.id] === 256 || r.id === 0 || used + r.unit > cap))
    }
  }
  assert.throws(() => allocateRanks(plan, limits.min - 1, 'equal', { 0: 9 }), /至少/)
  for (const n of [NaN, 0, 257, -1, 2.5]) {
    assert.throws(() => allocateRanks(plan, plan.total, 'equal', { 1: n }), /第 1 层/)
  }
  for (const n of [true, '2', -1, 1.5, 257]) {
    assert.throws(() =>
      readWorkflow(
        JSON.stringify({
          ...w,
          nodes: w.nodes.map((b) => (b === host ? { ...b, params: { [rankKey]: [n] } } : b)),
        }),
      ),
    )
  }
  host.params['components.adapter'] = 'lokr'
  assert.equal(rankBudget(w, host), undefined)
})
