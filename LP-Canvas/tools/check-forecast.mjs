import { fixture, http, waitUntil, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'
import assert from 'node:assert/strict'
const opts = await fixture()
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const button = (name) => page.getByRole('button', { name, exact: true })
  const native = opts.native.replace(
    'save_every = 2',
    'save_every = 2\nsave_every_epochs = 1\nema_window = 0.5',
  )
  await loadNative(page, native)
  await button('预检').click()
  const panel = page.locator('.forecast')
  await panel.locator('summary').click()
  assert.match(await panel.innerText(), /暂无匹配记录/)
  assert.match(await panel.innerText(), /任务编码缓存/)
  await page.getByLabel('参考速度', { exact: true }).fill('1')
  assert.match(await panel.innerText(), /4秒|4 秒/)
  assert.match(await panel.innerText(), /权重 4 份.*续训检查点 2 份/)
  await page.keyboard.press('Escape')
  const job = await api('/runs', await work(native))
  const done = await waitUntil(async () => {
    const r = await api('/runs/' + job.id)
    if (r.status === 'failed') throw Error(r.error)
    return r.status === 'succeeded' && r
  })
  await button('预检').click()
  await panel.getByText(/同配置记录/).waitFor()
  await panel.locator('summary').click()
  await page.screenshot({ path: 'local/forecast.png' })
  const a = await api('/runs/' + done.id + '/artifacts')
  const start = a.checkpoints.find((x) => x.step === 2)
  const { flow } = await api('/runs/' + job.id + '/derive', { mode: 'state', asset: start.id })
  const c = await api('/checks', { flow, target: flow.target })
  const v = await waitUntil(async () => {
    const r = await api('/checks/' + c.id)
    return r.state !== 'checking' && r
  })
  assert.equal(v.state, 'ready', JSON.stringify(v.error))
  assert.equal(v.forecast.source, 'history')
  assert.equal(v.forecast.counts.remaining, 2)
  assert.equal(v.forecast.counts.states, 1)
  assert.equal(v.forecast.counts.weights, 2)
  assert.ok(Math.abs(v.forecast.rate - 4 / done.result.metrics.update_seconds) < 1e-7)
  assert.ok(v.forecast.space.free_bytes > 0)
  assert.ok(v.forecast.space.cache_bytes > 0)
  assert.equal((await api('/runs')).total, 1)
  console.log('PASS manual forecast, historical forecast, actual throughput, resume and cadence')
}, opts)
