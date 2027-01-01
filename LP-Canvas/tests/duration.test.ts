import assert from 'node:assert/strict'
import test from 'node:test'
import { connect, example, newBlock, node, link, offline, readWorkflow } from '../src/flow/graph.ts'
import {
  durationChange,
  durationConflict,
  durationKey,
  durationValue,
  epochs,
  steps,
} from '../src/flow/duration.ts'
import { effective } from '../src/flow/modules.ts'
import { exchange } from '../src/flow/documents.ts'
import { providerFor, providers } from '../src/flow/valueLinks.ts'
import { hints } from '../src/flow/hints.ts'

const fields = offline.catalogs['moss_image_base/lora'].fields
const specs = offline.capabilities.nodes
test('duration uses a single target, remembers edits by unit and exports only the active one', () => {
  const w = example()
  const n = node(w, 'train')!
  n.params = { [steps]: 72, 'training.batch_size': 2 }
  n.inactive = { 'training.huber_delta': 0.1 }
  assert.equal(durationValue(n, epochs, fields), 1)
  Object.assign(n, durationChange(n, epochs, fields, 50))
  const reopened = node(readWorkflow(JSON.stringify(w)), 'train')!
  assert.equal(durationKey(reopened.params), epochs)
  assert.equal(durationValue(reopened, steps, fields), 72)
  const submitted = node(exchange(w, 'test'), 'train')!
  assert.deepEqual(submitted.params, { [epochs]: 50, 'training.batch_size': 2 })
  assert.equal(submitted.inactive, undefined)
  Object.assign(n, durationChange(n, steps, fields, 73))
  assert.equal(durationValue(n, epochs, fields), 50)
  assert.equal(n.inactive?.['training.huber_delta'], 0.1)
  assert.deepEqual(node(exchange(w, 'test'), 'train')!.params, { [steps]: 73, 'training.batch_size': 2 })
  const reset = durationChange(n, steps, fields)
  assert.equal(durationKey(reset.params), steps)
  assert.equal(steps in reset.params, false)
  assert.equal(durationChange(n, epochs, fields).params[epochs], 1)
})

test('zero epochs on legacy steps are ignored, ambiguous imports require an explicit choice', () => {
  const w = example(),
    n = node(w, 'train')!
  n.params = { [epochs]: 0, [steps]: 32 }
  assert.equal(durationKey(n.params), steps)
  assert.equal(durationConflict(n.params), false)
  assert.deepEqual(node(exchange(w, 'test'), 'train')?.params, { [steps]: 32 })
  assert.equal(n.params[epochs], 0)
  n.params[epochs] = 3
  assert.equal(durationConflict(n.params), true)
  assert.ok(hints(w, n, specs.train, fields).some((h) => h.field === epochs))
  const selected = durationChange(n, epochs, fields, durationValue(n, epochs, fields))
  assert.deepEqual(selected.params, { [epochs]: 3 })
  assert.deepEqual(selected.inactive, { [steps]: 32 })
})

test('both duration units occupy one shared input and disconnect restores the local goal', () => {
  const w = example(),
    n = node(w, 'train')!
  n.params = { [steps]: 20 }
  const src = newBlock('value', 10, 10, { [epochs]: 7 }, 'epoch-input')
  const other = newBlock('value', 10, 10, { [steps]: 30 }, 'step-input')
  w.nodes.push(src, other)
  w.edges.push(link(src.id, n.id, 'value'))
  const attached = { ...w }
  assert.equal(providerFor(providers(attached, n), steps), src)
  assert.deepEqual(effective(attached, n), { [epochs]: 7 })
  assert.deepEqual(node(exchange(attached, 'test'), 'train')!.params, {})
  assert.throws(
    () =>
      connect(
        attached,
        { node: other.id, id: 'value', side: 'out' },
        { node: n.id, id: 'value', side: 'in' },
        specs,
      ),
    /已接入共享参数/,
  )
  const detached = { ...w, edges: w.edges.filter((e) => e.source !== src.id) }
  assert.deepEqual(effective(detached, n), { [steps]: 20 })
})
