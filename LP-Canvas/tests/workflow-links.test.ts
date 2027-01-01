import { strict as assert } from 'node:assert'
import test from 'node:test'
import { example, newBlock, node, link, offline } from '../src/flow/graph.ts'
import { sharedWorkflow, bindWorkflow, linkCount, type LinkService } from '../src/flow/workflowLinks.ts'
import { hints } from '../src/flow/hints.ts'
import type { Params, Workflow } from '../src/flow/types.ts'

function original() {
  const w = example()
  w.from_run = 'secretRunId'
  w.note = '本地在 D:\\private\\model'
  const host = node(w, 'model')!
  host.params['model.root'] = '@models_afd/model'
  host.params['model.search_dirs'] = ['@models_afd/search1', '@models_afd/search2']
  host.params['model.cache_dir'] = '@cache_afd/private'
  host.inactive = { 'model.transformer': 'D:/private/old' }
  host.drafts = { anima: { 'model.root': '/home/private' } }
  const set = node(w, 'subset')!
  set.params['data.directory'] = '@data_afd/images'
  set.params['data.edits'] = [
    { action: 'add', tag: 'blue' },
    { image: 'private.png', exclude: true },
  ]
  set.subset_defaults = { 'data.directory': '@data_afd/local', 'data.prefix': 'person' }
  node(w, 'output')!.params['output.parent'] = '@output_afd/private/results'
  w.nodes.push(
    newBlock('dit', 0, 20, { 'model.transformer': '@models_afd/sensitive.safetensors' }, 'child'),
  )
  w.edges.push(link('child', 'model', 'dit'))
  const weights = newBlock(
    'weights',
    10,
    10,
    { 'resume.weights': '@output_afd/private/one.safetensors' },
    'init',
  )
  weights.origin = { run_id: 'secret', asset: 'private', sha256: 'abc', step: 1, ema: false }
  w.nodes.push(weights)
  return w
}
const service: LinkService = {
  async identify(items) {
    assert.deepEqual(
      items.map((s) => s.kind),
      ['model', 'dataset'],
    )
    assert.deepEqual(items[0].values['model.search_dirs'], ['@models_afd/search1', '@models_afd/search2'])
    assert.equal(items[0].values['model.transformer'], '@models_afd/sensitive.safetensors')
    return ['@model/moss_image_base/base', '@dataset/train']
  },
  async resolve(rows): Promise<Params[]> {
    assert.deepEqual(
      rows.map((r) => r.kind),
      ['model', 'dataset', 'output'],
    )
    return [
      {
        'model.root': '@models_next',
        'model.transformer': '@models_next/diffuser',
        'model.search_dirs': ['@models_next/temp'],
      },
      { 'data.directory': '@data_next' },
      { 'output.parent': '@output_next' },
    ]
  },
}
function checkClean(w: Workflow) {
  assert.doesNotMatch(JSON.stringify(w), /secret|private|sensitive|_afd|\.safetensors|[A-Z]:\\|\/home\//)
  assert.ok(!w.nodes.some((n) => n.inactive || n.origin || n.drafts))
}
test('share substitutes names, scrubs local identities and per-image edits and leaves source unchanged', async () => {
  const w = original(),
    raw = JSON.stringify(w)
  const share = await sharedWorkflow(w, '0.4.39', service)
  const x = share.flow
  assert.equal(JSON.stringify(w), raw)
  assert.equal(x.id, w.id)
  assert.equal(x.revision, w.revision)
  checkClean(x)
  assert.equal(share.removed, 1)
  assert.equal(share.redacted, 1)
  assert.equal(share.unbound, 1)
  assert.deepEqual(node(x, 'subset')!.subset_defaults, { 'data.prefix': 'person' })
  assert.deepEqual(node(x, 'subset')!.params['data.edits'], [{ action: 'add', tag: 'blue' }])
  assert.deepEqual(node(x, 'model')!.params['model.search_dirs'], ['@model/moss_image_base/base'])
  assert.equal(node(x, 'child')!.params['model.transformer'], '@model/moss_image_base/base')
  assert.deepEqual(linkCount(x), { count: 6, matchable: 5 })
  const result = await bindWorkflow(x, service)
  assert.equal(result.matched, 5)
  assert.equal(result.count, 1)
  assert.equal(node(result.flow, 'child')!.params['model.transformer'], '@models_next/diffuser')
  assert.deepEqual(node(result.flow, 'model')!.params['model.search_dirs'], ['@models_next/temp'])
  assert.equal(node(result.flow, 'subset')!.params['data.directory'], '@data_next')
  assert.deepEqual(node(result.flow, 'model')!.params['model.cache_dir'], undefined)
  checkClean(x)
})
test('external web references survive export while local and network folders do not', async () => {
  const sample = example()
  sample.note = '说明 https://example.org/tutorial?id=42'
  assert.equal((await sharedWorkflow(sample, '0.4.40')).flow.note, sample.note)
  for (const note of [
    '本地：/home/private',
    '//nas/private',
    '目录C:/private',
    'C:\\private',
    '目录 \\\\nas\\private',
  ]) {
    sample.note = note
    assert.equal((await sharedWorkflow(sample, '0.4.40')).flow.note, '[已隐藏本机路径]')
  }
})
test('offline export never reveals absolute paths, does not lose existing names, and flags unbound files', async () => {
  const x = (await sharedWorkflow(original(), '0.4.39')).flow
  checkClean(x)
  assert.equal(linkCount(x).matchable, 1)
  const n = node(x, 'model')!
  const fields = offline.catalogs['moss_image_base/lora'].fields
  assert.ok(hints(x, n, offline.capabilities.nodes.model, fields).find((i) => i.field === 'model.root'))
  const named = (await sharedWorkflow(original(), '0.4.39', service)).flow
  const resend = await sharedWorkflow(named, '0.4.39')
  assert.equal(node(resend.flow, 'subset')!.params['data.directory'], '@dataset/train')
  assert.equal((await bindWorkflow(named)).flow, named)
  const altered = original()
  altered.nodes[0].kind = 'future'
  await assert.rejects(sharedWorkflow(altered, '0.4.39'), /未知节点/)
})
test('partial results cannot replace a model or a path the user has chosen', async () => {
  const x = (await sharedWorkflow(original(), '0.4.39', service)).flow
  node(x, 'subset')!.params['data.directory'] = '@data_other/current'
  const y = await bindWorkflow(x, {
    ...service,
    async resolve(items) {
      assert.equal(items.length, 2)
      return [{ 'model.root': '@models_new' }, null]
    },
  })
  assert.equal(y.matched, 0)
  assert.equal(y.flow, x)
  assert.equal(node(x, 'subset')!.params['data.directory'], '@data_other/current')
})
