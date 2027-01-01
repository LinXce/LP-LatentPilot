import assert from 'node:assert/strict'
import test from 'node:test'
import { connect, example, link, offline, newBlock, node, readWorkflow } from '../src/flow/graph.ts'
import { effective, expandParts, mergeParts } from '../src/flow/modules.ts'
import { differences, exchange } from '../src/flow/documents.ts'
import { fieldOwner } from '../src/flow/preparation.ts'
import { hints } from '../src/flow/hints.ts'
import { updateMode } from '../src/flow/conditional.ts'
import {
  alignedSide,
  enableSizeEditor,
  mpKey,
  multiKey,
  stepKey,
  parseResolutions,
  resolutionList,
  resolutionKey,
  sizeChange,
  sizeKey,
  trainingDimensions,
  validMP,
} from '../src/flow/size.ts'
import type { Block, Workflow } from '../src/flow/types.ts'

const specs = offline.capabilities.nodes
const version = offline.capabilities.engine_version
const fields = offline.catalogs['moss_image_base/lora'].fields
const data = (w: Workflow) => node(w, 'dataset')!
const next = (n: Block, key: typeof mpKey | typeof resolutionKey, value?: number) => ({
  ...n,
  ...sizeChange(n, key, fields, value),
})

test('training dimensions use kept bucket area, independent of the configured ceiling', () => {
  const one = { width: 256, height: 256, raw: 1, kept: 1, dropped: 0, batches: 1 }
  const dropped = { ...one, width: 1024, height: 1024, dropped: 1, kept: 0, batches: 0 }
  assert.equal(trainingDimensions(), '')
  assert.equal(trainingDimensions([dropped]), '')
  assert.equal(trainingDimensions([one, dropped]), '训练尺寸 256 × 256')
  assert.equal(trainingDimensions([one], true), '噪声尺寸 256 × 256')
  assert.equal(
    trainingDimensions([{ ...one, width: 512, height: 96 }, one, dropped]),
    '训练分桶 2 种，最大 256 × 256',
  )
})

test('default, exact area and a reversible unit switch across each size owner', () => {
  for (const kind of ['dataset', 'buckets', 'value']) {
    const original = newBlock(kind, 0, 0, kind === 'value' ? { [resolutionKey]: 1024 } : {})
    assert.equal(sizeKey(original.params), resolutionKey)
    const mp = next(original, mpKey)
    assert.deepEqual(mp.params, { [mpKey]: 1.048576 })
    const edited = next(mp, mpKey, 1)
    const res = next(edited, resolutionKey)
    assert.deepEqual(res.params, { [resolutionKey]: 992 })
    assert.deepEqual(res.inactive, { [mpKey]: 1 })
    assert.deepEqual(next(res, mpKey).params, { [mpKey]: 1 })
    assert.deepEqual(next(next(res, resolutionKey, 768), mpKey).params, { [mpKey]: 0.589824 })
    assert.deepEqual(next(edited, mpKey).params, { [mpKey]: 1.048576 })
    assert.deepEqual(next(next(mp, mpKey, 0.004096), resolutionKey).params, { [resolutionKey]: 64 })
    assert.deepEqual(next(next(mp, mpKey, 4.194304), resolutionKey).params, { [resolutionKey]: 2048 })
  }
  assert.equal(alignedSide(1, { ...fields[resolutionKey], multiple_of: 8 }), 1000)
  for (let i = 64; i <= 2048; i += 16) assert.equal(alignedSide(i ** 2 / 1e6, fields[resolutionKey]), i)
})

test('one pixel precision, invalid imports and hint routing', () => {
  const w = example()
  const host = data(w)
  for (const value of [NaN, Infinity, 1.0000001]) assert.ok(!validMP(value))
  for (const value of [0.004096, 0.524287, 0.524288, 1, 1.000001, 4.194304]) assert.ok(validMP(value))
  for (const value of [0, -2, 0.004095, 4.194305, 0.00000001, 1.0111111]) {
    host.params = { [mpKey]: value }
    assert.ok(hints(w, host, specs.dataset, fields).some((i) => i.field === mpKey))
    assert.throws(() => sizeChange(host, mpKey, fields, value))
  }
  host.params = { [mpKey]: 1, [resolutionKey]: 1024 }
  assert.throws(() => readWorkflow(JSON.stringify(w)), /只能设置一个/)
})

test('draft, exchange, split, merge and preview identity use only the active size', () => {
  const w = example()
  const host = data(w)
  host.params = { [mpKey]: 1, 'data.buckets': true, 'data.max_tokens': 4097 }
  const original = exchange(w, version)
  Object.assign(host, sizeChange(host, resolutionKey, fields))
  const draft = readWorkflow(JSON.stringify(w))
  assert.equal(data(draft).inactive?.[mpKey], 1)
  const transmitted = exchange(draft, version)
  assert.equal(data(transmitted).inactive, undefined)
  assert.equal(data(transmitted).params[resolutionKey], 992)
  assert.ok(differences(original, transmitted, 'train').length)
  const split = { ...draft, ...expandParts(draft, data(draft), specs, 'buckets') }
  const child = fieldOwner(split, data(split), mpKey, specs)
  assert.equal(child.kind, 'buckets')
  assert.equal(child.inactive?.[mpKey], 1)
  Object.assign(child, sizeChange(child, mpKey, fields))
  const sent = exchange(split, version)
  assert.deepEqual(data(sent).params, { 'data.max_tokens': 4097 })
  assert.deepEqual(node(sent, child.id)!.params, { [mpKey]: 1, 'data.buckets': true })
  const merged = { ...split, ...mergeParts(split, data(split), specs, 'buckets') }
  assert.deepEqual(data(merged).params, data(original).params)
})

test('a shared MP replaces a local side, preserves it on detach and cannot be bound twice', () => {
  const w = example()
  const host = data(w)
  host.params[resolutionKey] = 768
  const src = newBlock('value', 0, 0, { [mpKey]: 0.75 }, 'mp')
  const other = newBlock('value', 0, 0, { [resolutionKey]: 1024 }, 'side')
  w.nodes.push(src, other)
  w.edges.push(link(src.id, host.id, 'value'))
  assert.deepEqual(effective(w, host), { [mpKey]: 0.75 })
  assert.equal(fieldOwner(w, host, resolutionKey, specs), src)
  assert.deepEqual(data(exchange(w, version)).params, {})
  assert.throws(
    () =>
      connect(
        w,
        { node: other.id, side: 'out', id: 'value' },
        { node: host.id, side: 'in', id: 'value' },
        specs,
      ),
    /已接入共享参数/,
  )
  const split = { ...w, ...expandParts(w, host, specs, 'buckets') }
  assert.equal(fieldOwner(split, data(split), resolutionKey, specs).id, src.id)
  assert.equal(split.edges.filter((e) => e.source === src.id).length, 1)
  const child = split.nodes.find((n) => n.kind === 'buckets')!
  assert.deepEqual(node(exchange(split, version), child.id)!.params, {})
  assert.deepEqual(effective(split, data(split)), { [mpKey]: 0.75 })
  assert.throws(() => mergeParts(split, data(split), specs, 'buckets'), /请先断开共享参数/)
  const detached = { ...split, edges: split.edges.filter((e) => e.source !== src.id) }
  assert.deepEqual(effective(detached, data(detached)), { [resolutionKey]: 768 })
  const merged = { ...detached, ...mergeParts(detached, data(detached), specs, 'buckets') }
  assert.deepEqual(effective(merged, data(merged)), { [resolutionKey]: 768 })
})

test('an older catalog exposes a marked editor only, never claims engine support', () => {
  const live = structuredClone(offline)
  const part = live.capabilities.nodes.buckets.module!
  const unsupported = [mpKey, multiKey, stepKey]
  part.fields = part.fields.filter((k) => !unsupported.includes(k))
  for (const c of Object.values(live.catalogs)) for (const key of unsupported) delete c.fields[key]
  enableSizeEditor(live, offline)
  enableSizeEditor(live, offline)
  for (const key of unsupported) {
    assert.equal(part.fields.filter((k) => k === key).length, 1)
    for (const c of Object.values(live.catalogs)) assert.equal(c.fields[key].editorOnly, true)
    for (const c of Object.values(offline.catalogs)) assert.equal(c.fields[key].editorOnly, undefined)
  }
})

test('multiple reference sides round trip independently of an exact MP draft and bucket grid', () => {
  for (const kind of ['dataset', 'buckets', 'value']) {
    const original = newBlock(kind, 0, 0, { [mpKey]: 1 })
    const multi = { ...original, ...sizeChange(original, multiKey, fields) }
    assert.deepEqual(multi.params, { [multiKey]: [512, 768, 1024] })
    const custom = { ...multi, ...sizeChange(multi, multiKey, fields, [960, 512, 512]) }
    const single = next(custom, resolutionKey)
    assert.deepEqual(single.params, { [resolutionKey]: 992 })
    assert.deepEqual(next(single, mpKey).params, { [mpKey]: 1 })
    const again = { ...single, ...sizeChange(single, multiKey, fields) }
    assert.deepEqual(again.params, { [multiKey]: [512, 960] })
    assert.deepEqual(next(again, mpKey).params, { [mpKey]: 1 })
    assert.deepEqual(sizeChange(again, multiKey, fields).params, multi.params)
  }
  const grid = { [multiKey]: [512, 768, 1024], [stepKey]: 64, 'data.buckets': true }
  const square = updateMode(grid, {}, 'data.buckets', false, 'dataset', fields)
  assert.equal(square.params[stepKey], undefined)
  assert.equal(square.inactive[stepKey], 64)
  assert.deepEqual(
    updateMode(square.params, square.inactive, 'data.buckets', true, 'dataset', fields).params,
    grid,
  )
})

test('multiple size parsing, step constraints and invalid workflow imports', () => {
  const multi = fields[multiKey]
  assert.deepEqual(parseResolutions('1024，512 768、512; 1024', multi), [512, 768, 1024])
  for (const input of ['', ' ', '0', '511', '-64', '0x100', '1.5', '64,NaN', '4096', '512x768'])
    assert.throws(() => parseResolutions(input, multi))
  for (const bad of [[], [true], ['64'], [64, 15], {}]) assert.throws(() => resolutionList(bad, multi))
  const w = example()
  const host = data(w)
  host.params = { [multiKey]: [64, 128], [stepKey]: 128 }
  assert.ok(hints(w, host, specs.dataset, fields).some((e) => e.field === stepKey))
  host.params[stepKey] = 32
  assert.equal(hints(w, host, specs.dataset, fields).filter((e) => e.field === stepKey).length, 0)
  host.params[mpKey] = 1
  assert.throws(() => readWorkflow(JSON.stringify(w)), /只能设置一个/)
})

test('multi-size providers own the same slot across split, merge and submission', () => {
  const w = example()
  const host = data(w)
  host.params = { [resolutionKey]: 768, [stepKey]: 64 }
  const src = newBlock('value', 0, 0, { [multiKey]: [512, 1024] }, 'scales')
  w.nodes.push(src)
  w.edges.push(link(src.id, host.id, 'value'))
  assert.equal(fieldOwner(w, host, resolutionKey, specs), src)
  assert.equal(fieldOwner(w, host, mpKey, specs), src)
  const draft = readWorkflow(JSON.stringify(w))
  assert.deepEqual(effective(draft, data(draft)), { [multiKey]: [512, 1024], [stepKey]: 64 })
  const split = { ...w, ...expandParts(w, host, specs, 'buckets') }
  const sent = exchange(split, version)
  assert.deepEqual(data(sent).params, {})
  assert.deepEqual(sent.nodes.find((n) => n.kind === 'buckets')!.params, { [stepKey]: 64 })
  const detached = { ...split, edges: split.edges.filter((e) => e.source !== src.id) }
  const merged = { ...detached, ...mergeParts(detached, data(detached), specs, 'buckets') }
  assert.deepEqual(effective(merged, data(merged)), host.params)
})
