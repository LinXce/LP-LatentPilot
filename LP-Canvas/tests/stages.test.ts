import test from 'node:test'
import assert from 'node:assert/strict'
import {
  example,
  modelChain,
  staged,
  newBlock,
  link,
  node,
  selection,
  readWorkflow,
} from '../src/flow/graph.ts'
import { appendStage, detachStage, maxStages } from '../src/flow/stages.ts'
import { changeAdapter } from '../src/flow/modelSwitch.ts'
import { warmupChange, warmupSteps, warmupRatio } from '../src/flow/warmup.ts'
import { branchCatalog } from '../src/flow/graph.ts'

test('stage insertion and detachment isolate siblings and preserve the parked duration', () => {
  const w = example()
  const train = node(w, w.target)!
  const old = { ...train.params }
  const first = appendStage(w, train)!
  const a = { ...w, ...first.change }
  const other = newBlock('train', 0, 0)
  const shared = {
    ...a,
    nodes: [...a.nodes, other],
    edges: [...a.edges, link(first.stage.id, other.id, 'adapted')],
  }
  const b = { ...shared, ...appendStage(shared, node(shared, w.target)!)!.change }
  assert.equal(modelChain(b, b.target).stages.length, 2)
  assert.equal(modelChain(b, other.id).stages.length, 1)
  assert.ok(staged(b, train))
  const c = { ...b, ...detachStage(b, train) }
  const d = { ...c, ...detachStage(c, train) }
  assert.equal(staged(d, train), false)
  assert.deepEqual(node(d, w.target)?.params, old)
  assert.equal(staged(d, other), true)
  assert.equal(modelChain(d, w.target).adapter?.id, modelChain(d, other.id).adapter?.id)
  assert.deepEqual(readWorkflow(JSON.stringify(d)), d)
})
test('methods, disabled warmup and omitted warmup survive independent stage edits', () => {
  const w = example()
  const first = appendStage(w, node(w, w.target)!)!
  first.stage.params['lora.targets'] = 'attention'
  const a = { ...w, ...first.change }
  const adapter = modelChain(a, a.target).adapter!
  const b = { ...a, nodes: changeAdapter(a, adapter, 'lokr') }
  const stage = node(b, first.stage.id)!
  assert.equal(selection(b, stage)[1], 'lokr')
  assert.equal(stage.params['lokr.targets'], 'attention')
  assert.ok(!('lora.targets' in stage.params))
  const fields = branchCatalog(b, stage).fields
  const disabled = { ...stage, ...warmupChange(stage, warmupSteps, fields, 0) }
  assert.equal(disabled.params[warmupSteps], 0)
  const reset = warmupChange(disabled, warmupRatio, fields)
  assert.ok(!(warmupRatio in reset.params) && !(warmupSteps in reset.params))
  let chain = a
  for (let i = 1; i < maxStages; i++)
    chain = { ...chain, ...appendStage(chain, node(chain, chain.target)!)!.change }
  assert.equal(appendStage(chain, node(chain, chain.target)!), undefined)
})
