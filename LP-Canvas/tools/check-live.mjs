import { withPage } from './with-engine.mjs'
import { fixture, http, waitUntil, submitNative } from './flows.mjs'
import assert from 'node:assert/strict'
const opts = await fixture()
const conf =
  opts.native.replace('max_steps = 4', 'max_steps = 5000').replace('save_every = 2', 'save_every = 0') +
  '\n[sample]\nprompts = ["blue"]\nnegative_prompt = "red"\nsteps = 2\nwidth = 64\nheight = 64\nskip_layer = -1\n'
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const button = (name) => page.getByRole('button', { name, exact: true })
  let path = ''
  const tick = async (fn) =>
    waitUntil(async () => {
      const r = await api(path)
      if (['failed', 'interrupted'].includes(r.status))
        throw Error(JSON.stringify([r.error, r.result?.issues]))
      return fn(r) && r
    })
  try {
    await submitNative(page, conf)
    path = '/runs/' + (await page.locator('.run-body').getAttribute('data-current'))
    const before = await tick((r) => r.progress?.step > 0)
    const id = before.id
    await page.locator('.run-body[data-status="running"]').waitFor()
    await page.evaluate(() => {
      window.closedStreams = []
      const close = EventSource.prototype.close
      EventSource.prototype.close = function () {
        window.closedStreams.push(this.url)
        return close.call(this)
      }
    })
    const compact = page.waitForRequest((r) => r.url().endsWith('/monitor?counts=true'))
    await button('设置').click()
    await compact
    await page.locator('.settings-page').waitFor()
    assert.ok(
      await page.evaluate((key) => window.closedStreams.some((url) => url.includes(key + '/stream')), id),
    )
    assert.equal(await page.locator('.run-panel,.device-summary,dialog[open]').count(), 0)
    const requests = []
    const collect = (r) => requests.push(r.method() + ' ' + r.url())
    page.on('request', collect)
    await button('生图采样').click()
    await page.getByText('训练队列有任务，空闲后可生成').waitFor()
    await button('前往模型管理添加底模').waitFor()
    assert.ok(!(await button('核对出图数量').isEnabled()))
    assert.ok(!requests.some((url) => url.includes('sampling=true')))
    assert.equal(await page.locator('[data-trial-run]').count(), 0)
    assert.equal(await page.locator('.rail-link[aria-label="训练队列"] b').textContent(), '1')
    await tick((row) => row.progress?.step > before.progress.step)
    page.off('request', collect)
    assert.ok(
      !requests.some(
        (url) => url.startsWith('POST') || /\/(events|stream|devices|trials|artifacts)\b/.test(url),
      ),
      JSON.stringify(requests),
    )
    const connected = page.waitForRequest((r) => r.url().includes(id + '/stream?after='))
    await button('返回训练队列').click()
    await connected
    assert.equal(await page.locator('.run-body').getAttribute('data-current'), id)
    await button('训练控制').click()
    await button('暂停训练').click()
    const r = await tick((r) => r.live?.revision === 2)
    await button('继续训练').waitFor()
    assert.ok(r.live.paused)
    const paused = await api('/monitor')
    assert.equal(paused.run.activity.event, 'training_paused')
    assert.equal(paused.run.progress.step, r.live.step)
    assert.equal(paused.run.progress.eta_seconds, undefined)
    assert.equal(paused.run.progress.it_per_sec, undefined)
    await api(path + '/live', { action: 'pause', revision: 0 }, 409)
    await button('立即保存').click()
    await tick((r) => r.live?.revision === 4)
    const text = page.getByLabel('临时提示词', { exact: true })
    await text.fill('green')
    await button('立即采样 · 1 张').click()
    const s = await tick((r) => r.live?.revision === 6)
    assert.equal(s.progress.step, r.live.step)
    assert.match(s.live.message, /采样已完成/)
    await text.fill('')
    await button('立即采样 · 1 张').click()
    await tick((r) => r.live?.revision === 8)
    const epoch = Math.ceil(r.live.step / r.plan.steps_per_epoch) + 10
    await page.getByLabel('停止轮次').fill(String(epoch))
    await button('设定停止').click()
    await button('取消提前停止').waitFor()
    const step = epoch * r.plan.steps_per_epoch
    assert.equal((await api(path)).live.stop_step, step)
    await page.screenshot({ path: 'local/live.png' })
    await button('继续训练').click()
    await button('返回监视器').click()
    const done = await tick((r) => r.status === 'stopped')
    assert.equal(done.progress.step, step)
    assert.equal(done.result.samples.length, 2)
    assert.equal(done.result.samples[0].manual, true)
    assert.equal(done.result.checkpoints.at(-1).step, step)
    assert.equal(done.result.integrity, 'verified')
    const checkpoint = (await api(path + '/artifacts')).checkpoints.at(-1)
    await api(path + '/derive', { mode: 'extend', asset: checkpoint.id, additional: 1 }, 422)
    await api(path + '/live', { action: 'save', revision: 12 }, 409)
    const parked = await api('/runs', await work(conf))
    path = '/runs/' + parked.id
    await tick((r) => r.progress?.step > 0)
    await api(path + '/live', { action: 'pause', revision: 0 })
    await tick((r) => r.live?.paused)
    const other = await api('/runs', await work(opts.native))
    await api(path + '/live', { action: 'park', revision: 2 })
    const released = await tick((r) => r.status === 'stopped')
    assert.ok(released.result.checkpoints.length)
    assert.ok((await api('/runs')).paused)
    assert.equal((await api('/runs/' + other.id)).status, 'queued')
    await api('/runs/' + other.id + '/control', { action: 'cancel' })
    await api('/queue', { paused: false })
    console.log('paused, saved, sampled twice, stopped at epoch boundary and parked')
  } finally {
    if (path) {
      const r = await api(path)
      if (['running', 'starting'].includes(r.status)) await api(path + '/control', { action: 'stop' })
      await waitUntil(async () => !(await api('/runs?active=true')).total, 50000)
    }
  }
}, opts)
