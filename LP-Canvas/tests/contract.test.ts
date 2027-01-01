import test from 'node:test'
import assert from 'node:assert/strict'
import contract from './contract-v1.json' with { type: 'json' }
import { offline, readWorkflow, selection } from '../src/flow/graph.ts'
import { hints } from '../src/flow/hints.ts'
import { exchange } from '../src/flow/documents.ts'
import { effective } from '../src/flow/modules.ts'
test('engine v1 examples retain valid or locally missing resources, flag wrong ports and protect newer documents', () => {
  assert.equal(contract.api, offline.capabilities.api)
  assert.equal(contract.workflow, offline.capabilities.workflow)
  for (const item of contract.cases) {
    const read = () => readWorkflow(JSON.stringify(item.flow))
    if (item.id === 'newer') {
      assert.throws(read, /不兼容/)
      continue
    }
    const w = read()
    assert.deepEqual(w, item.flow)
    if (item.scope === 'preview') {
      assert.equal(w.nodes.find((n) => n.id === item.target)?.kind, 'preview')
      assert.equal(w.target, '')
      const subset = w.nodes.find((n) => n.kind === 'subset')!
      assert.equal(effective(w, subset)['data.fixed_caption'], 'lake')
      assert.equal(effective(w, subset)['data.flip'], true)
      assert.deepEqual(exchange(w, offline.capabilities.engine_version).nodes, w.nodes)
    }
    if (item.id === 'fine_control') {
      const active = (id: string) =>
        effective(
          w,
          w.nodes.find((node) => node.id === id)!,
        )
      assert.equal(active('runtime')['runtime.kernel_mode'], 'auto')
      assert.equal(active('attn')['lora.rank'], 4)
      assert.equal(active('ffn')['lora.rank'], 4)
      assert.deepEqual(active('attn')['lora.projections'], ['q', 'v'])
      assert.equal(active('adapter')['lora.down_init'], 'weight_svd_nodc')
      assert.equal(active('adapter')['lora.svd_drop_loud'], 1)
      assert.equal(active('dataset')['data.validation_every'], 1)
      assert.equal(active('train')['training.gradient_every'], 1)
      assert.equal(active('train')['training.dynamic_batch_size'], true)
      assert.deepEqual(exchange(w, offline.capabilities.engine_version).nodes, w.nodes)
    }
    if (item.id.startsWith('missing_')) {
      const base = item.id.slice('missing_'.length)
      const method = base === 'anima' ? 'lora' : 'lokr'
      assert.deepEqual(selection(w), [base, method])
      assert.deepEqual(exchange(w, offline.capabilities.engine_version).nodes, w.nodes)
    }
    const fields = offline.catalogs[selection(w).join('/')].fields
    const issues = w.nodes.flatMap((n) => hints(w, n, offline.capabilities.nodes[n.kind], fields))
    if (item.id === 'port') assert.ok(issues.some((h) => h.port === 'data'))
    else assert.deepEqual(issues, [])
  }
})
