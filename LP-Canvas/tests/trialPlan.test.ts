import assert from 'node:assert/strict'
import test from 'node:test'
import { offline } from '../src/flow/graph.ts'
import {
  trialInputs,
  singlePlan,
  cost,
  invalidPlan,
  strengthsFrom,
  weightsForTrial,
  variantLabel,
  trialPath,
} from '../src/run/trialPlan.ts'
import type { Trial } from '../src/run/trialPlan.ts'
import { trialMatrices } from '../src/run/trialMatrix.ts'
import type { Artifact } from '../src/run/protocol.ts'
const fields = offline.catalogs['moss_image_base/lora'].fields
test('standalone requests and labels have no dependency on training identifiers', () => {
  assert.equal(trialPath(''), '/sampling')
  assert.equal(trialPath('saved/run'), '/runs/saved%2Frun/trials')
  const asset = '@library/new.safetensors'
  const source = {
    name: 'entry',
    base_model: 'moss_image_base',
    group: 'dir',
    weights: {
      [asset]: { adapter: 'lokr' as const, name: 'new.SAFETENSORS', layers: 1, step: 0, ema: false },
    },
  }
  assert.equal(variantLabel(new Map(), { asset, strength: -0.75 }, [asset], source), 'LoKr · new × -0.75')
  const { sample } = trialInputs({ prompts: ['blue'], width: 512, height: 768 })
  const local = {
    sample,
    assets: [asset, '@output/other.safetensors'],
    strengths: [0.65, 1],
    baseline: true,
  }
  assert.equal(invalidPlan(local, fields), '')
  assert.equal(cost(local), 5)
  assert.equal(cost(singlePlan(local.sample, asset, 1)), 1)
})

test('trial has no automatic fan-out from the training schedule', () => {
  const raw = {
    prompts: ['first', { prompt: 'second', width: 640, height: 480 }],
    seed: 101,
    width: 800,
    height: 640,
  }
  const { sample, saved } = trialInputs(raw)
  assert.equal(sample.prompts.length, 1)
  assert.equal(sample.prompts[0].width, 800)
  assert.equal(saved.length, 2)
  sample.prompts[0].prompt = 'new'
  assert.equal(saved[0].prompt, 'first')
  const p = { sample, assets: ['a', 'b'], strengths: strengthsFrom('0.8，1'), baseline: true }
  assert.equal(cost(p), 5)
  assert.equal(invalidPlan(p, fields), '')
  p.sample.prompts = saved
  assert.equal(cost(p), 10)
  for (const text of ['a', '0', '1,1', '1,NaN', 'Infinity', '']) {
    assert.ok(invalidPlan({ ...p, strengths: strengthsFrom(text) }, fields))
  }
  assert.ok(invalidPlan({ ...p, assets: Array(32).fill('x') }, fields))
  assert.ok(invalidPlan({ ...p, sample: { ...sample, seed: 2 ** 32 - 1 } }, fields))
})
test('single sampling never submits the other prompts, strengths or hidden baseline', () => {
  const { sample, saved } = trialInputs({ prompts: ['red', 'blue'], seed: 22, width: 64, height: 64 })
  sample.prompts = saved
  const base = singlePlan(sample, '', 0.7)
  assert.deepEqual([base.assets, base.strengths, base.baseline], [[], [], true])
  assert.equal(invalidPlan(base, fields), '')
  assert.equal(cost(base), 1)
  assert.equal(base.sample.prompts[0].prompt, 'red')
  assert.ok(invalidPlan({ ...base, baseline: false }, fields))
  assert.ok(invalidPlan({ ...base, sample }, fields))
  assert.ok(invalidPlan({ ...base, strengths: [0.5] }, fields))
  const weight = singlePlan(sample, 'chosen', 0.75)
  assert.equal(cost(weight), 1)
  assert.deepEqual([weight.assets, weight.strengths, weight.baseline], [['chosen'], [0.75], false])
  assert.ok(invalidPlan(singlePlan(sample, 'chosen', 0), fields))
  assert.equal(sample.prompts.length, 2)
})

test('only verified exports can be proposed, preferring the newest ordinary weights', () => {
  const a = { id: '1', sha256: 'valid', step: 4 } as Artifact
  const list = [
    { ...a, id: '2', ema: true },
    { ...a, id: '3', step: 5, inspect_only: true },
    { ...a, id: '' },
    a,
  ]
  assert.deepEqual(
    weightsForTrial(list).map((x) => x.id),
    ['1', '2'],
  )
  assert.equal(list[0].id, '2')
})

function comparison() {
  const sample = trialInputs({ prompts: ['red', 'blue'], width: 80, height: 64 }).sample
  sample.prompts.push({ ...sample.prompts[0], prompt: 'blue' })
  const files = new Map(
    ['b', 'a', 'c'].map((id, i) => [id, { id, step: i === 0 ? 200 : 100, ema: i === 1 } as Artifact]),
  )
  const trial: Trial = {
    id: 'job',
    run: 'run',
    phase: 'drawing',
    created: 0,
    directory: 'tmp',
    plan: { assets: ['b', 'a', 'c'], strengths: [1, -0.5, 0.6], baseline: true, sample },
    count: 20,
    variants: [
      { asset: '', strength: 0 },
      { asset: 'b', strength: 0.6 },
      { asset: 'a', strength: -0.5 },
      { asset: 'c', strength: 1 },
      { asset: 'b', strength: 1 },
    ],
    images: [
      [0, 0],
      [1, 0],
      [4, 0],
      [3, 1],
      [3, 0],
      [2, 0],
    ].map(([slot, prompt]) => ({
      slot,
      prompt,
      seed: prompt + 42,
      path: 'fixture',
      width: 80,
      height: 64,
    })),
    favorites: [5, 3, 0, 1],
  }
  return { trial, files }
}
test('matrix axes keep original image indices for shuffled variants, missing cells and multiple prompts', () => {
  const { trial, files } = comparison()
  const copy = structuredClone(trial)
  const [first] = trialMatrices(trial, files, 0)
  assert.equal(first.reference, 0)
  assert.equal(first.baseline, false)
  assert.deepEqual(first.strengths, [-0.5, 0, 0.6, 1])
  assert.deepEqual(
    first.rows.map((row) => row.asset),
    ['c', 'a', 'b'],
  )
  assert.deepEqual(
    first.rows.map((row) => row.cells),
    [
      [undefined, 0, undefined, 4],
      [5, 0, undefined, undefined],
      [undefined, 0, 1, 2],
    ],
  )
  const [next] = trialMatrices(trial, files, 1)
  assert.equal(next.baseline, false)
  assert.equal(next.reference, undefined)
  assert.equal(next.rows[0].cells[3], 3)
  assert.equal(next.rows.flatMap((row) => row.cells).filter((x) => x != null).length, 1)
  assert.deepEqual(trial, copy)
  trial.images = []
  assert.equal(trialMatrices(trial, files, 0)[0].rows.length, 3)
})
test('starred matrices group by prompt, keep a sparse intersection empty and support a baseline-only star', () => {
  const { trial, files } = comparison()
  const [a, b] = trialMatrices(trial, files, 'favorites')
  assert.deepEqual(a.strengths, [-0.5, 0, 0.6])
  assert.deepEqual(
    a.rows.map((row) => row.cells),
    [
      [5, 0, undefined],
      [undefined, 0, 1],
    ],
  )
  assert.equal(a.reference, 0)
  assert.deepEqual(b.strengths, [1])
  assert.deepEqual(b.rows[0].cells, [3])
  assert.equal(b.baseline, false)
  trial.favorites = [0]
  const [only] = trialMatrices(trial, files, 'favorites')
  assert.equal(only.reference, 0)
  assert.equal(only.rows.length, 0)
  trial.favorites = []
  assert.deepEqual(trialMatrices(trial, files, 'favorites'), [])
})
test('a missing historical weight keeps its own row and slot even without a baseline', () => {
  const { trial, files } = comparison()
  trial.plan.baseline = false
  files.delete('c')
  const [matrix] = trialMatrices(trial, files, 0)
  assert.equal(matrix.baseline, false)
  assert.equal(matrix.rows[2].asset, 'c')
  assert.equal(matrix.rows[2].ordinal, 3)
  assert.equal(matrix.rows[2].cells[2], 4)
  assert.equal(variantLabel(files, trial.variants[3], trial.plan.assets), '历史权重 3 × 1')
})
