import assert from 'node:assert/strict'
import test from 'node:test'
import { exposeKernels, effective, mergeParts } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import { offline, example, link, node, newBlock } from '../src/flow/graph.ts'

const specs = offline.capabilities.nodes
const policy = 'runtime.kernel_mode'
const mode = 'runtime.compute_mode'
test('runtime through precision to policy has one owner, preserves the old local fallback, and round trips', () => {
  const w = example()
  const runtime = newBlock('runtime', 0, 0, { [mode]: 'fast_int8', [policy]: 'legacy' }, 'runtime')
  w.nodes.push(runtime)
  w.edges.push(link('runtime', 'train', 'runtime'))
  const split = exposeKernels(w, runtime, specs)
  const graph = { ...w, nodes: split.nodes, edges: split.edges }
  const precision = graph.nodes.find((n) => n.kind === 'precision')!
  const op = node(graph, split.selected)!
  assert.equal(op.params[policy], 'legacy')
  op.params[policy] = 'experimental'
  assert.equal(effective(graph, runtime)[policy], 'experimental')
  assert.equal(effective({ ...graph, edges: graph.edges.slice(0, -1) }, runtime)[policy], 'legacy')
  const sent = exchange(graph, 'test')
  assert.deepEqual(
    sent.nodes.filter((n) => policy in n.params).map((n) => n.kind),
    ['kernels'],
  )
  assert.equal(exposeKernels(graph, runtime, specs).nodes, graph.nodes)
  assert.throws(() => mergeParts(graph, runtime, specs, 'precision'), /下一级/)
  const joined = { ...graph, ...mergeParts(graph, precision, specs) }
  assert.equal(
    node({ ...joined, ...mergeParts(joined, runtime, specs) }, runtime.id)?.params[policy],
    'experimental',
  )
  assert.equal(runtime.params[policy], 'legacy')
})
test('split preserves shared values and inactive strategy across deterministic recipients', () => {
  const w = example()
  const r = newBlock('runtime', 0, 0, {}, 'runtime')
  // Older workflows without a strategy use the deterministic engine default.
  delete r.acceleration
  r.inactive = { [policy]: 'experimental' }
  w.nodes.push(r)
  const graph = { ...w, ...exposeKernels(w, r, specs) }
  const op = node(graph, graph.selected)!
  const p = graph.nodes.find((n) => n.kind === 'precision')!
  assert.equal(op.params[policy], 'experimental')
  const other = newBlock('precision', 0, 0, { [mode]: 'fast_bf16' }, 'other')
  graph.nodes.push(other)
  graph.edges.push(link(op.id, other.id, 'kernels'))
  const small = { ...graph, ...mergeParts(graph, p, specs) }
  assert.equal(node(small, p.id)?.inactive?.[policy], 'experimental')
  assert.equal(effective(small, other)[policy], 'experimental')
  const source = newBlock('value', 0, 0, { [policy]: 'auto' }, 'v')
  const linked = { ...w, nodes: [...w.nodes, source], edges: [...w.edges, link('v', 'runtime', 'value')] }
  const shared = { ...linked, ...exposeKernels(linked, r, specs) }
  assert.equal(shared.edges.find((e) => e.source === 'v')?.target, shared.selected)
  assert.equal(effective(shared, r)[policy], 'auto')
  assert.deepEqual(
    exchange(shared, 'test')
      .nodes.filter((n) => Object.hasOwn(n.params, policy))
      .map((n) => n.id),
    ['v'],
  )
})
