import assert from 'node:assert/strict'
import test from 'node:test'
import { offline, readCatalogs } from '../src/flow/catalog.ts'
import { alignDataNames } from '../src/flow/dataNames.ts'
import { enableSizeEditor } from '../src/flow/size.ts'

const [first, second] = Object.keys(offline.catalogs)

test('matching pairs reuse their tables, live metadata and editor shims leave the bundle intact', async () => {
  const before = JSON.stringify(offline)
  const capabilities = structuredClone(offline.capabilities)
  capabilities.components.compatibility = capabilities.components.compatibility.slice(0, 2)
  capabilities.nodes.subset.title = '数据子集'
  const catalogs = await readCatalogs(capabilities, offline, async () => assert.fail('redundant request'))
  assert.deepEqual(Object.keys(catalogs), [first, second])
  assert.equal(catalogs[first], offline.catalogs[first])
  alignDataNames({ capabilities, catalogs }, offline)
  enableSizeEditor({ capabilities, catalogs }, offline)
  assert.equal(JSON.stringify(offline), before)
})

test('same version with a changed default fetches just the affected pair', async () => {
  const cap = structuredClone(offline.capabilities)
  cap.catalog_revisions![first] = '0'.repeat(64)
  const changed = structuredClone(offline.catalogs[first])
  changed.fields['data.resolution'].default = 448
  const paths: string[] = []
  const tables = await readCatalogs(cap, offline, async (path) => {
    paths.push(path)
    return changed
  })
  assert.equal(paths.length, 1)
  const params = new URLSearchParams(paths[0].split('?')[1])
  assert.equal(params.get('base_model') + '/' + params.get('adapter'), first)
  assert.equal(tables[first].fields['data.resolution'].default, 448)
  assert.equal(tables[second], offline.catalogs[second])
})

test('old engines, missing local metadata and different versions cannot reuse stale defaults', async () => {
  const cap = structuredClone(offline.capabilities)
  const local = structuredClone(offline)
  cap.components.compatibility = cap.components.compatibility.slice(0, 1)
  const fetch = async () => structuredClone(offline.catalogs[first])
  const fetched = async () => {
    const result = await readCatalogs(cap, local, fetch)
    assert.notEqual(result[first], local.catalogs[first])
    assert.deepEqual(result[first], offline.catalogs[first])
  }
  cap.engine_version = 'different'
  await fetched()
  cap.engine_version = offline.capabilities.engine_version
  delete local.catalogs[first]
  await fetched()
  local.catalogs[first] = structuredClone(offline.catalogs[first])
  delete local.capabilities.catalog_revisions
  await fetched()
  delete cap.catalog_revisions
  await fetched()
  await assert.rejects(
    readCatalogs(cap, local, async () => {
      throw Error('disconnected')
    }),
    /disconnected/,
  )
})
