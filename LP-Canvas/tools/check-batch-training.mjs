import assert from 'node:assert/strict'
import { cp, readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, loadNative, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
const extra = resolve(opts.home, '另一份图片')
await cp(resolve(process.env.LP_FIXTURE, 'data'), extra, { recursive: true })
opts.args.push('--data', extra)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const pausedOnly = process.env.LP_CHECK_PAUSED_ONLY === '1'
  if (pausedOnly) await api('/queue', { paused: true })
  const data = (await api('/resources')).roots.filter((r) => r.role === 'data')
  const second = data.find((r) => r.path === extra)
  const first = data.find((r) => r.path === resolve(process.env.LP_FIXTURE, 'data'))
  assert.ok(first && second, JSON.stringify(data))
  const batch = page.locator('dialog.batch-training')
  const button = (name, scope = batch) => scope.getByRole('button', { name, exact: true })
  const add = (name, directory) =>
    api('/library/save', { kind: 'dataset', name, payload: { 'data.directory': directory } })
  await add('素材 A', first.ref)
  await add('素材 B', second.ref)
  const stale = await add('过期', first.ref)
  await loadNative(page, opts.native)
  await button('训练准备', page).click()
  const prepare = page.locator('dialog.prepare')
  await button('批量训练', prepare).click()
  const select = (name) => batch.locator('.picks button').filter({ hasText: name }).click()
  await select('素材 A')
  await select('过期')
  await api('/library/remove', { id: stale.id, revision: stale.revision })
  await button('逐项预检').click()
  await batch.getByText(/整批尚未入队/).waitFor({ timeout: 90000 })
  assert.equal((await api('/runs')).runs.length, 0)
  await button('移除 过期').click()
  await select('素材 B')
  await button('逐项预检').click()
  const go = button('全部入队 · 2 项')
  await go.waitFor({ timeout: 90000 })
  assert.equal((await api('/runs')).runs.length, 0)
  await page.screenshot({ path: 'local/batch-training.png' })
  // Drop the first acknowledgement AFTER the transaction has committed.
  const requests = []
  await page.route('**/api/v1/runs/batch', async (route) => {
    requests.push(route.request().postDataJSON())
    const response = await route.fetch()
    assert.equal((await response.json()).request_id, requests.at(-1).request_id)
    if (requests.length === 1) return route.abort('failed')
    if (requests.length === 2)
      return route.fulfill({ json: { ...(await response.json()), request_id: 'unrelated' } })
    await route.fulfill({ response })
  })
  await go.click()
  await button('用原编号重试').click()
  await button('用原编号重试').click()
  await batch.waitFor({ state: 'detached' })
  assert.equal(requests.length, 3)
  assert.deepEqual(requests[0], requests[1])
  assert.deepEqual(requests[0], requests[2])
  if (pausedOnly) {
    const { runs, total } = await api('/runs')
    assert.equal(total, 2)
    for (const [index, row] of runs.reverse().entries()) {
      assert.equal(row.status, 'queued')
      assert.equal(row.name, index ? 'same-02-素材 B' : 'same-01-素材 A')
      const { flow, config } = await api('/runs/' + row.id + '/snapshot')
      assert.equal(config.output.name, row.name)
      assert.equal(
        flow.nodes.find((n) => n.kind === 'subset').params['data.directory'],
        index ? second.ref : first.ref,
      )
    }
    console.log('PASS paused batch admission, lost and foreign receipts, two distinct snapshots')
    return
  }
  const done = await waitUntil(async () => {
    const runs = (await api('/runs')).runs
    assert.equal(runs.length, 2)
    return runs.every((r) => ['succeeded', 'failed'].includes(r.status)) && runs
  })
  assert.notEqual(done[0].directory, done[1].directory)
  for (const [index, row] of done.reverse().entries()) {
    assert.equal(row.status, 'succeeded', row.error)
    assert.equal(row.name, index ? 'same-02-素材 B' : 'same-01-素材 A')
    const read = async (file) => JSON.parse(await readFile(resolve(row.directory, file), 'utf8'))
    const flow = await read('workflow.lpflow.json')
    const cfg = (await read('resolved.json')).config
    assert.equal(cfg.output.name, row.name)
    assert.equal(cfg.training.max_steps, 4)
    assert.equal(
      flow.nodes.find((n) => n.kind === 'subset').params['data.directory'],
      index ? second.ref : first.ref,
    )
    assert.equal(flow.nodes.find((n) => n.kind === 'output').params['output.name'], row.name)
    assert.equal((await api('/runs/' + row.id)).result?.integrity, 'verified')
  }
  await button('训练准备', page).click()
  assert.equal(await prepare.locator('.output-name input').inputValue(), 'same')
  console.log('Two real isolated training outputs, all-or-none, loss of acknowledgement, source untouched.')
}, opts)
