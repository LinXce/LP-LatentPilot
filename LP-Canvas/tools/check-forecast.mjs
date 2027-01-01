import { fixture, http, waitUntil, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'
import assert from 'node:assert/strict'
const opts = await fixture()
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const button = (name) => page.getByRole('button', { name, exact: true })
  const native = opts.native.replace(
    'save_every = 2',
    'save_every = 2\nsave_every_epochs = 1\nema_window = 0.5\nwarmup_steps = 1',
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
  const previous = page.locator('.check .previous')
  assert.match(await previous.locator('summary').innerText(), /主要设置相同/)
  await page.keyboard.press('Escape')
  await loadNative(page, native.replace('max_steps = 4', 'max_steps = 12').replace('rank = 4', 'rank = 2'))
  await button('预检').click()
  await previous.locator('summary').click()
  assert.match(await previous.innerText(), /2 项设置变化/)
  assert.equal(await previous.locator('tbody tr').count(), 2)
  await previous.screenshot({ path: 'local/compare-settings.png' })
  await page.keyboard.press('Escape')
  await loadNative(
    page,
    native
      .replace('max_steps = 4', 'max_epochs = 3\nloss = "mae"')
      .replace('resolution = 64', 'megapixels = 0.004096')
      .replace('warmup_steps = 1', 'warmup_ratio = 0.25')
      .replace('rank = 4', 'rank = 4\ndropout = 0.1'),
  )
  await button('预检').click()
  await previous.locator('summary').click()
  const fields = previous.locator('tbody tr')
  await fields.first().waitFor()
  assert.match(await fields.filter({ hasText: '训练长度' }).innerText(), /4 步\s+3 轮/)
  assert.match(await fields.filter({ hasText: '图像尺寸' }).innerText(), /64 px\s+0\.004096 MP/)
  assert.match(await fields.filter({ hasText: '学习率预热' }).innerText(), /1 步\s+25%/)
  assert.equal(await fields.count(), 5)
  await previous.screenshot({ path: 'local/compare-modes.png' })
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
  assert.ok(done.result.metrics.update_checks > 0)
  assert.ok(done.result.metrics.update_changes > 0)
  assert.equal(v.forecast.timing.phase_reserved_mib, undefined)
  assert.equal(v.forecast.counts.remaining, 2)
  assert.equal(v.forecast.previous.id, done.id)
  assert.equal(v.estimates.layer_map.next_step, 3)
  assert.equal(v.plan.remaining_exposure, v.plan.exposure / 2)
  assert.equal(done.plan.by_source, undefined)
  assert.equal(done.plan.by_resolution, undefined)
  assert.equal(v.forecast.counts.states, 1)
  assert.equal(v.forecast.counts.weights, 2)
  assert.ok(Math.abs(v.forecast.rate - 4 / done.result.metrics.update_seconds) < 1e-7)
  assert.ok(v.forecast.space.free_bytes > 0)
  assert.ok(v.forecast.space.cache_bytes > 0)
  assert.equal((await api('/runs')).total, 1)
  // Only replay the CUDA display fields in the page. The CPU run and its history stay unmodified.
  await page.keyboard.press('Escape')
  await page.route('**/api/v1/checks/*', async (route) => {
    const response = await route.fetch()
    const data = await response.json()
    if (data.state === 'ready') {
      data.effective.runtime.device = 'cuda'
      Object.assign(data.forecast.timing, {
        reserved_mib: 1890,
        phase_reserved_mib: { text: 12042, train: 1890, save: 1750 },
        phase_source: 'similar',
      })
    }
    await route.fulfill({ response, json: data })
  })
  await button('预检').click()
  await panel.locator('summary').click()
  const peaks = panel.locator('.phase-memory')
  await peaks.waitFor()
  assert.match(await panel.innerText(), /训练进程参考保留峰值 1\.85 GiB/)
  assert.match(await peaks.locator('.peak-label').innerText(), /文本编码 11\.76 GiB/)
  assert.deepEqual(await peaks.locator('.highest dt').allTextContents(), ['文本编码'])
  assert.equal(await peaks.locator('dt').count(), 3)
  await peaks.screenshot({ path: 'local/forecast-phases.png' })
  console.log('PASS manual forecast, historical forecast, actual throughput, resume and cadence')
}, opts)
