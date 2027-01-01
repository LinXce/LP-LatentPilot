import test from 'node:test'
import assert from 'node:assert/strict'
import contract from './contract-v1.json' with { type: 'json' }
import { offline, readWorkflow, selection } from '../src/flow/graph.ts'
import { hints } from '../src/flow/hints.ts'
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
    const fields = offline.catalogs[selection(w).join('/')].fields
    const issues = w.nodes.flatMap((n) => hints(w, n, offline.capabilities.nodes[n.kind], fields))
    if (item.id === 'port') assert.ok(issues.some((h) => h.port === 'data'))
    else assert.deepEqual(issues, [])
  }
})
