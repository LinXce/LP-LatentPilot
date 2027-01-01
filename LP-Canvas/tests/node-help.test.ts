import assert from 'node:assert/strict'
import test from 'node:test'
import { purpose } from '../src/flow/nodeHelp.ts'
import { offline } from '../src/flow/graph.ts'

test('every node in the installed catalog has a purpose in the node picker', () => {
  const nodes = offline.capabilities.nodes
  assert.deepEqual(Object.keys(purpose).sort(), Object.keys(nodes).sort())
  for (const [kind, description] of Object.entries(purpose)) {
    assert.ok(description.length > 6 && description !== nodes[kind].title, kind)
  }
})
