import test from 'node:test'
import assert from 'node:assert/strict'
import { example, readWorkflow } from '../src/flow/graph.ts'
import { validEdits, previewLabels } from '../src/flow/datasetEdits.ts'
import { mixtureChange, mixtureKey, shareKey, repeatKey } from '../src/flow/mixture.ts'
import { datasetResource } from '../src/library/subsets.ts'
import { applyPreset } from '../src/library/bindings.ts'
import { updateMode } from '../src/flow/conditional.ts'

test('changing folders does not reuse masks and per-image edits by coincidence', () => {
  const w = example()
  const n = w.nodes.find((n) => n.kind === 'subset')!
  const add = { action: 'add' as const, tag: 'silver' }
  n.params = {
    'data.directory': '@a',
    'data.mask_directory': '@m',
    'data.mask_floor': 0.3,
    'data.edits': [add, { image: 'same.png', exclude: true }],
    'data.regularization': 'class',
  }
  const result = applyPreset(
    w,
    'dataset',
    { 'data.directory': '@b', 'data.mask_directory': '@c' },
    n.id,
    true,
  )
  const expected = { 'data.directory': '@b', 'data.edits': [add], 'data.regularization': 'class' }
  assert.deepEqual(result.nodes.find((x) => x.id === n.id)?.params, expected)
  assert.deepEqual(updateMode(n.params, undefined, 'data.directory', '@b').params, expected)
  assert.equal(n.params['data.mask_directory'], '@m')
  assert.equal(datasetResource(n.params)['data.mask_directory'], '@m')
  const held = updateMode(n.params, undefined, 'data.validation_only', true)
  assert.equal(held.params['data.regularization'], undefined)
  assert.equal(
    updateMode(held.params, held.inactive, 'data.validation_only', false).params['data.regularization'],
    'class',
  )
})

test('edits are portable data, training ratio remains local to the node', () => {
  const w = example()
  const n = w.nodes.find((n) => n.kind === 'subset')!
  const edits = [
    { image: '内层/a.png', x: 0, y: 0.9 },
    { action: 'replace' as const, tag: 'blue', to: 'red' },
  ]
  n.params = { 'data.edits': edits, 'data.sampling_share': 20 }
  assert.deepEqual(readWorkflow(JSON.stringify(w)), w)
  assert.deepEqual(datasetResource(n.params), { 'data.edits': edits })
  assert.equal(
    previewLabels('blue, blue sky, white', [
      { action: 'replace', tag: 'blue', to: 'red' },
      { action: 'remove', tag: 'white' },
      { action: 'add', tag: 'red' },
    ]),
    'red, blue sky',
  )
  for (const invalid of [
    [{ image: '../img.png', exclude: true }],
    [{ image: 'img.png', x: 1.1 }],
    [{ action: 'add', tag: 'a,b' }],
    [{ action: 'replace', tag: 'a' }],
    [
      { image: 'a', x: 0 },
      { image: 'A', y: 1 },
    ],
  ]) {
    assert.equal(validEdits(invalid), false)
  }
})
test('mixture mode preserves a repeat draft and submits a single setting', () => {
  const n = example().nodes.find((n) => n.kind === 'subset')!
  n.params = { [repeatKey]: 7 }
  Object.assign(n, mixtureChange(n, shareKey, 60))
  assert.equal(mixtureKey(n.params), shareKey)
  assert.deepEqual(n.params, { [shareKey]: 60 })
  assert.equal(n.inactive?.[repeatKey], 7)
  Object.assign(n, mixtureChange(n, repeatKey, n.inactive?.[repeatKey]))
  assert.deepEqual(n.params, { [repeatKey]: 7 })
  assert.equal(n.inactive?.[shareKey], 60)
})
