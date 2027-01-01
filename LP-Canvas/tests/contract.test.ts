import test from 'node:test'
import assert from 'node:assert/strict'
import contract from './contract-v1.json' with { type: 'json' }
import { offline, readWorkflow, selection } from '../src/flow/graph.ts'
import { hints } from '../src/flow/hints.ts'
import { exchange } from '../src/flow/documents.ts'
import { effective } from '../src/flow/modules.ts'
import { selectedItem, validateCollection, type Collection } from '../src/library/collections.ts'
import type { Item } from '../src/library/state.ts'
import { criteria, nextOrder, libraryPageSize } from '../src/library/order.ts'
import { pageSize } from '../src/ui/pathListing.ts'
import { galleryPayload } from '../src/library/subsets.ts'
import { groups, encodings, ages } from '../src/ui/storage.ts'
import { fieldsForTuning } from '../src/flow/tuning.ts'

test('runtime probes expose only the agreed performance fields', () => {
  assert.ok(offline.capabilities.features.includes('local_tuning'))
  assert.deepEqual(fieldsForTuning, contract.local_tuning.fields)
})

test('storage cleanup targets only shared encodings in the service contract', () => {
  assert.ok(offline.capabilities.features.includes('storage'))
  assert.deepEqual(Object.keys(groups), contract.storage.groups)
  assert.deepEqual(encodings, contract.storage.preview.kinds)
  assert.deepEqual(ages, contract.storage.ages)
})

test('shared resource search capabilities, initial order and page limits', () => {
  for (const flag of ['library_sort', 'browse_filter']) {
    assert.ok(offline.capabilities.features.includes(flag))
  }
  assert.deepEqual(
    criteria.map(({ field }) => nextOrder('updated:asc', field)),
    contract.library_sort.first_order,
  )
  assert.equal(libraryPageSize, contract.library_sort.limit)
  assert.equal(pageSize, contract.browse_filter.limit)
})

test('gallery accepts directory and pairing settings without the draft or training options', () => {
  assert.ok(offline.capabilities.features.includes('dataset_gallery'))
  assert.ok(offline.capabilities.features.includes('dataset_quality'))
  const { payload } = contract.dataset_gallery
  assert.deepEqual(
    galleryPayload({
      ...payload,
      'data.fixed_caption': 'private',
      'data.prefix': 'prefix',
      'data.flip': true,
      'data.repeats': 7,
    }),
    payload,
  )
})

test('shared library sets preserve the default, secondary paths, subset order and independent settings', () => {
  assert.ok(offline.capabilities.features.includes('library_sets'))
  for (const example of contract.library_sets) {
    const kind = example.kind
    assert.ok(kind === 'model' || kind === 'dataset')
    const group = validateCollection(kind, example.collection as Collection)
    assert.deepEqual(group, example.collection)
    const payload = group.entries[group.primary].params
    const row: Item = {
      id: 'sample',
      kind,
      name: example.name,
      revision: 1,
      updated: 0,
      info: {},
      collection: group,
      issues: [],
      payload,
    }
    assert.deepEqual(selectedItem(row, group.primary).payload, payload)
    if (kind === 'model') {
      assert.deepEqual(payload['model.search_dirs'], ['@models_pipeline/parts'])
      assert.equal(
        (selectedItem(row, 0).payload as Record<string, unknown>)['model.search_dirs'],
        undefined,
      )
    } else {
      assert.equal(payload['data.repeats'], 3)
      assert.equal(group.entries[1].params['data.validation_only'], true)
    }
  }
})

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
      const data = effective(
        w,
        w.nodes.find((n) => n.kind === 'dataset')!,
      )
      if (item.id === 'mp_preview') {
        assert.equal(data['data.megapixels'], 0.005123)
        assert.ok(!('data.resolution' in data))
      } else {
        assert.equal(data['data.resolution'], 64)
        assert.ok(!('data.megapixels' in data))
      }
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
