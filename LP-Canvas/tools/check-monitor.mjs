import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
import { fixture, http, submitNative, waitUntil } from './flows.mjs'

const opts = await fixture()
console.log('home', opts.home)
const draftKey = 'lp.canvas.workflow.v1'
const hide = (page, hidden) =>
  page.evaluate((value) => {
    // Trigger the same event as a tab change without relying on headless tab focus.
    Object.defineProperty(document, 'hidden', { configurable: true, value })
    Object.defineProperty(document, 'visibilityState', {
      configurable: true,
      value: value ? 'hidden' : 'visible',
    })
    document.dispatchEvent(new Event('visibilitychange'))
  }, hidden)
async function footprint(page) {
  const entries = await page.locator('script[src]').evaluateAll((nodes) => nodes.map((s) => s.src))
  assert.equal(entries.length, 1)
  // A cached response may report zero decodedBodySize. Measure the actual
  // served asset independently of the browser's in-memory resource cache.
  const response = await page.request.get(entries[0])
  assert.ok(response.ok())
  return { elements: await page.locator('*').count(), scripts: (await response.body()).length }
}

await withPage(async (page, server) => {
  const { api } = await http(server)
  const requests = []
  page.on('request', (r) => {
    const u = new URL(r.url())
    if (u.pathname.startsWith('/api/v1/')) requests.push(u.pathname.slice(8) + u.search)
  })
  const button = (name) => page.getByRole('button', { name, exact: true })
  const open = () => button('轻量监视').click()
  const waitMonitor = () => page.waitForURL('**/monitor.html')
  const back = async () => {
    await page.getByRole('link', { name: '返回画布' }).click()
    await page.locator('.connection i.lit').waitFor()
    await page.locator('.run-panel').waitFor()
  }
  const draft = () => page.evaluate((key) => localStorage.getItem(key), draftKey)
  // A failed handshake on the first visit must recover without opening the editor.
  await page.route('**/api/v1/session', (r) => r.fulfill({ status: 503, body: 'unavailable' }))
  await page.goto(server.url + '/monitor.html')
  await page.locator('#stage[data-state=lost]').waitFor()
  assert.equal(await page.locator('#metrics').isVisible(), false)
  assert.match(await page.locator('#warning').innerText(), /无法连接/)
  await page.unroute('**/api/v1/session')
  await button('刷新').click()
  await page.locator('#stage[data-state=empty]').waitFor()
  await page.goto(server.url)
  await page.locator('.connection i.lit').waitFor()
  const full = await footprint(page)
  await page.locator('.panel-toggle').click()
  await open()
  await waitMonitor()
  await page.locator('#stage[data-state=empty]').waitFor()
  assert.equal(await page.locator('#metrics').isVisible(), false)
  assert.match(await page.locator('#frequency').innerText(), /15 秒/)
  const small = await footprint(page)
  assert.ok(small.scripts > 0 && small.scripts < full.scripts / 4)
  assert.ok(small.elements < full.elements / 2)
  await back()
  await api('/queue', { paused: true })
  await page.evaluate(() => {
    window.streams = new Set()
    window.EventSource = class extends EventSource {
      constructor(...args) {
        super(...args)
        window.streams.add(this)
      }
      close() {
        super.close()
        window.streams.delete(this)
      }
    }
  })
  const native = opts.native
    .replace('max_steps = 4', 'max_steps = 256')
    .replace('save_every = 2', 'save_every = 0')
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  // Import opens a new page with no history. Switching must also protect
  // the undo stack in the background page.
  await page.locator('.page-tab[aria-selected=true]').dblclick()
  const rename = page.getByLabel('重命名工作流')
  await rename.fill('后台草稿')
  await rename.press('Enter')
  await submitNative(page, native)
  assert.equal(await page.locator('.page-tab').count(), 2)
  assert.equal(
    await page.locator('.run-meter i').evaluate((el) => getComputedStyle(el).transitionDuration),
    '0s',
  )
  const key = await page.locator('.run-body').getAttribute('data-current')
  const inspect = () => api('/runs/' + key)
  await page.waitForFunction(() => window.streams.size === 1)
  // A closed queue still supplies the inspector's history selector.
  const labelResponse = page.waitForResponse((r) => r.url().includes('/monitor?counts=true&workflow='))
  await page.locator('[title="收起监视器"]').click()
  const compact = await (await labelResponse).json()
  assert.deepEqual(Object.keys(compact.recent[0]).sort(), ['id', 'name', 'status', 'target', 'workflow'])
  assert.equal(compact.recent[0].id, key)
  assert.equal(compact.run, undefined)
  await page.waitForFunction(() => window.streams.size === 0)
  const history = page.getByRole('combobox', { name: '画布观察记录' })
  await history.locator('option[value="' + key + '"]').waitFor({ state: 'attached' })
  assert.equal(await history.inputValue(), key)
  const lightweight = page.waitForResponse('**/api/v1/monitor?counts=true')
  await page.locator('[title="收起参数"]').click()
  assert.deepEqual(await (await lightweight).json(), { active: 1, queued: 1, paused: true, closing: false })
  await page.locator('.panel-toggle').click()
  await page.waitForFunction(() => window.streams.size === 1)
  await open()
  await page.getByText(/各页签的撤销和重做记录会清空/).waitFor()
  await button('留在画布').click()
  await page.locator('.page-tab').first().click()
  await page.keyboard.press('Control+z')
  assert.doesNotMatch(await page.locator('.page-tab').first().innerText(), /后台草稿/)
  await page.keyboard.press('Control+y')
  assert.match(await page.locator('.page-tab').first().innerText(), /后台草稿/)
  await page.locator('.page-tab').last().click()
  assert.equal((await inspect()).status, 'queued')
  await hide(page, true)
  assert.equal(await page.evaluate(() => window.streams.size), 0)
  await page.waitForTimeout(200)
  requests.length = 0
  await api('/queue', { paused: false })
  const row = await waitUntil(async () => {
    const r = await inspect()
    return ['succeeded', 'failed', 'interrupted'].includes(r.status) && r
  })
  assert.equal(row.status, 'succeeded', row.error)
  assert.equal(row.progress.step, 256)
  assert.equal(row.result.integrity, 'verified')
  assert.deepEqual(requests, [], 'hidden editor should not refresh')
  await hide(page, false)
  await page.locator('[data-status=succeeded]').waitFor()
  assert.match(await page.locator('.facts').innerText(), /256 \/ 256/)
  const before = JSON.parse(await draft())
  await page.evaluate(() => {
    localStorage.setItem('lp.canvas.theme', 'dark')
    localStorage.setItem('lp.canvas.design', 'minimal')
    localStorage.setItem('lp.canvas.font', 'light')
  })
  requests.length = 0
  await open()
  await button('保存草稿并切换').click()
  await waitMonitor()
  await page.locator('#stage[data-state=succeeded]').waitFor()
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark')
  assert.equal(await page.locator('html').getAttribute('data-design'), 'minimal')
  await page.evaluate(() => {
    localStorage.setItem('lp.canvas.design', 'classic')
    window.dispatchEvent(new StorageEvent('storage', { key: 'lp.canvas.design', newValue: 'classic' }))
  })
  assert.equal(await page.locator('html').getAttribute('data-design'), 'classic')
  assert.equal(await page.locator('article').evaluate((el) => getComputedStyle(el).borderRadius), '0px')
  assert.match(await page.evaluate(() => getComputedStyle(document.body).fontFamily), /DengXian/)
  assert.equal(await page.locator('#step').innerText(), '256')
  assert.equal(await page.locator('#percent').innerText(), '100%')
  assert.ok(await page.locator('#page-hint').isHidden())
  assert.match(await page.title(), /^100% · .+ · 轻量监视 · LP-LatentPilot$/)
  assert.equal(await page.locator('#loss').innerText(), row.progress.loss.toPrecision(5))
  assert.match(await page.locator('#epoch').innerText(), new RegExp('^' + row.progress.epoch + ' / '))
  assert.equal(await page.locator('#eta').innerText(), '—')
  assert.deepEqual(requests, ['session', 'monitor'])
  assert.equal(await page.locator('canvas,.run-panel,#app').count(), 0)
  const example = await api('/monitor')
  example.active = 2
  example.queued = 1
  Object.assign(example.run, { stage: 'train', status: 'running', activity: null })
  Object.assign(example.run.progress, { step: 128, it_per_sec: 0.5, eta_seconds: 120 })
  let lost = false
  await page.route('**/api/v1/monitor', (r) => (lost ? r.abort() : r.fulfill({ json: example })))
  await button('刷新').click()
  await page.locator('#stage[data-state=running]').waitFor()
  assert.match(await page.locator('#frequency').innerText(), /每 5 秒/)
  assert.equal(await page.locator('#speed').innerText(), '2.00 s/it')
  assert.equal(await page.locator('#percent').innerText(), '50%')
  assert.ok(await page.locator('#page-hint').isVisible())
  assert.match(await page.title(), /^50% · .+ · 轻量监视 · LP-LatentPilot$/)
  for (const [width, height] of [
    [320, 580],
    [640, 400],
    [1440, 900],
  ]) {
    await page.setViewportSize({ width, height })
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  }
  await hide(page, true)
  requests.length = 0
  await page.waitForTimeout(5300)
  assert.deepEqual(requests, [], 'hidden monitor should not poll')
  lost = true
  await hide(page, false)
  await page.locator('#stage[data-state=lost]').waitFor()
  assert.equal(await page.locator('#step').innerText(), '128')
  assert.equal(await page.locator('#warning').isVisible(), true)
  await page.unroute('**/api/v1/monitor')
  await button('刷新').click()
  await page.locator('#stage[data-state=succeeded]').waitFor()
  assert.equal(await page.locator('#warning').isVisible(), false)
  await back()
  await page.locator('[data-status=succeeded]').waitFor()
  assert.match(await page.locator('.page-tab').first().innerText(), /后台草稿/)
  const after = JSON.parse(await draft())
  assert.deepEqual(after.nodes, before.nodes)
  assert.equal(after.id, before.id)
  const newer = JSON.stringify({ ...after, name: '其他窗口的编辑' })
  await page.evaluate(([key, value]) => localStorage.setItem(key, value), [draftKey, newer])
  await open()
  await page.getByText(/当前页签无法在返回时自动恢复/).waitFor()
  assert.equal(await draft(), newer)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await page.locator('[data-status=succeeded]').waitFor()
  await page.evaluate((key) => {
    const save = Storage.prototype.setItem
    Storage.prototype.setItem = function (k, value) {
      if (k === key) throw new DOMException('Simulated full quota', 'QuotaExceededError')
      return save.call(this, k, value)
    }
  }, draftKey)
  await page.locator('.flowname').click()
  const name = page.getByLabel('工作流名称')
  await name.fill('空间已满时的改动')
  await name.press('Tab')
  await name.press('Escape')
  await open()
  await button('保存草稿并切换').click()
  await page.getByText(/当前页签无法在返回时自动恢复/).waitFor()
  assert.match(await page.locator('.page-tab[aria-selected=true]').innerText(), /空间已满时的改动/)
  assert.equal(JSON.parse(await draft()).name, '其他窗口的编辑')
  assert.equal((await api('/runs')).total, 1)
  console.log(
    'PASS hidden training, resume, isolated summary, dark mode, compact widths, stale data, draft safety',
    { full, small },
  )
}, opts)
