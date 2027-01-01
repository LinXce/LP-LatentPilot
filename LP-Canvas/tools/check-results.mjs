import { withPage } from './with-engine.mjs'
import { fixture, http, submitNative, waitUntil } from './flows.mjs'
import { resolve } from 'node:path'
import { readFile } from 'node:fs/promises'
import assert from 'node:assert/strict'

const opts = await fixture()
const native = opts.native
  .replace('max_steps = 4', 'max_steps = 512')
  .replace('save_every = 2', 'save_every = 256')
console.log('results', opts.home)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const btn = (name, scope = page) => scope.getByRole('button', { name, exact: true })
  const shot = (name) => page.screenshot({ path: 'local/journey-' + name + '.png' })
  const panel = page.locator('.run-panel')
  const body = panel.locator('.run-body')
  const cue = page.locator('.queue-cue')
  const queue = page.locator('.panel-toggle')
  const job = (id) => panel.locator('[data-run="' + id + '"]')
  const collapse = () => page.locator('[title="收起监视器"]').click()
  const visible = async (selector) => {
    const overflow = await page.evaluate(
      (selector) =>
        [...document.querySelectorAll(selector)]
          .filter((el) => el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 2)
          .map((el) => [el.className, el.clientWidth, el.scrollWidth]),
      selector,
    )
    assert.deepEqual(overflow, [])
  }
  await queue.click()
  await btn('打开训练准备').click()
  await page.locator('dialog.prepare').waitFor()
  await page.keyboard.press('Escape')
  await api('/queue', { paused: true })
  let request
  page.on('request', (r) => {
    if (r.method() === 'POST' && r.url().endsWith('/runs')) request = r.postDataJSON()
  })
  await submitNative(page, native)
  const id = await body.getAttribute('data-current')
  await body.locator('.run-advice').filter({ hasText: '队列已暂停' }).waitFor()
  const second = await api('/runs', { ...request, request_id: crypto.randomUUID() })
  await page.locator('[title="刷新任务"]').click()
  await job(second.id).click()
  await body.and(page.locator('[data-current="' + second.id + '"]')).waitFor()
  const nodes = await page.locator('[data-node]').count()
  assert.ok(nodes > 0)
  await page.keyboard.press('Delete')
  assert.equal(await page.locator('[data-node]').count(), nodes)
  const old = await panel.boundingBox()
  await btn('展开监视器').click()
  assert.ok((await panel.boundingBox()).height > old.height)
  assert.equal(await page.locator('.workspace').getAttribute('inert'), '')
  await page.keyboard.press('Escape')
  assert.equal(await page.locator('.workspace').getAttribute('inert'), null)
  await btn('定位队首任务').click()
  await body.and(page.locator('[data-current="' + id + '"]')).waitFor()
  const base = page.viewportSize()
  for (const [width, height] of [
    [320, 570],
    [390, 760],
    [800, 400],
    [1024, 680],
  ]) {
    await page.setViewportSize({ width, height })
    await visible('.bar,.run-head,.run-panel,.run-head .tabs,.run-body,.run-meta,.progress-metrics')
    assert.ok((await body.locator('.progress-metrics').boundingBox()).height > 65)
    if (width === 320) await shot('queue-narrow')
  }
  await page.setViewportSize(base)
  await job(second.id).click()
  await body.and(page.locator('[data-current="' + second.id + '"]')).waitFor()
  await btn('取消排队').click()
  await btn('确认取消排队').click()
  await page.locator('[data-status=canceled]').waitFor()
  assert.match(await body.innerText(), /没有开始训练/)
  await collapse()
  await cue.filter({ hasText: '等待恢复出队' }).waitFor()
  await cue.click()
  await body.and(page.locator('[data-current="' + id + '"]')).waitFor()
  console.log(
    'PASS empty queue, narrow monitor, keyboard isolation, pause, cancellation and same-name head',
  )
  // A different window resumes the queue while cancellation is still on screen.
  await btn('取消排队').click()
  const cancel = page.locator('.task-control')
  await api('/queue', { paused: false })
  await cancel.getByRole('alert').filter({ hasText: '取消排队已失效' }).waitFor({ timeout: 25000 })
  assert.ok(await btn('确认取消排队', cancel).isDisabled())
  assert.equal(await btn('确认停止训练', cancel).count(), 0)
  await btn('返回', cancel).click()
  await page.locator('[data-status=running]').waitFor({ timeout: 90000 })
  // Collapse once the engine has a real update. Fast CPUs can complete the
  // entire tiny model before the second 4-second compact poll.
  await waitUntil(async () => {
    const row = await api('/runs/' + id)
    if (['failed', 'interrupted'].includes(row.status)) throw new Error(row.error)
    return row.progress?.step > 0
  })
  const requests = []
  page.on('request', (r) => {
    if (r.url().includes('/api/v1/')) requests.push(r.url().split('/api/v1/')[1])
  })
  await collapse()
  await panel.waitFor({ state: 'detached' })
  requests.length = 0
  await cue.locator('.cue-steps').waitFor({ timeout: 90000 })
  assert.match(await cue.innerText(), /512 步/)
  await shot('progress')
  for (const [width, height] of [
    [320, 570],
    [390, 750],
    [800, 400],
    [1060, 680],
  ]) {
    await page.setViewportSize({ width, height })
    await visible('.bar,.queue-cue')
  }
  await page.setViewportSize(base)
  await waitUntil(async () => {
    const row = await api('/runs/' + id)
    if (['failed', 'interrupted'].includes(row.status)) throw new Error(row.error)
    return row.status === 'succeeded'
  })
  await cue.filter({ hasText: /查看结果|查看产物/ }).waitFor({ timeout: 16000 })
  assert.ok(requests.some((r) => r.startsWith('monitor?counts=false')))
  assert.ok(
    !requests.some((r) => /\/events|\/stream|\/metrics|^runs[/?]/.test(r)),
    JSON.stringify(requests),
  )
  await shot('done')
  await cue.click()
  await body.locator('.recent-result.weight').waitFor()
  assert.equal(await body.getAttribute('data-current'), id)
  const row = await api('/runs/' + id)
  const file = row.result.exports.find((e) => e.step === 512 && !e.ema)
  assert.ok(file.id && file.sha256)
  const path = resolve(row.directory, file.path)
  assert.match(await body.locator('.weight').innerText(), /第 512 步/)
  await page.evaluate(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: {
        writeText: async (value) => {
          window.copiedPath = value
        },
      },
    })
  })
  await btn('复制权重路径').click()
  assert.equal(await page.evaluate(() => window.copiedPath), path)
  const download = page.waitForEvent('download')
  await page.getByRole('link', { name: '下载最新权重' }).click()
  const copy = await download
  assert.deepEqual(await readFile(await copy.path()), await readFile(path))
  await shot('weight')
  await btn('指标', panel).click()
  assert.match(await body.locator('.facts').innerText(), /本次训练用时/)
  assert.doesNotMatch(await body.locator('.facts').innerText(), /剩余/)
  await btn('查看产物', body).click()
  await btn('展开监视器').click()
  await shot('result')
  await btn('还原监视器').click()
  console.log(
    'PASS collapsed progress without detailed polls, verified latest weight, exact path and bytes',
    id,
  )
  // Change only one browser response. The actual completed run stays untouched.
  await page.route('**/api/v1/runs/' + id, async (route) => {
    const response = await route.fetch()
    const record = await response.json()
    await route.fulfill({
      response,
      json: {
        ...record,
        status: 'failed',
        result: null,
        progress: null,
        error: '测试失败原因：图片不可用',
      },
    })
  })
  await btn('指标', panel).click()
  await job(id).click()
  await page.locator('[data-status=failed]').waitFor()
  assert.match(await body.locator('.run-advice').innerText(), /图片不可用/)
  await btn('查看日志', body).click()
  await body.locator('.task-error').filter({ hasText: '图片不可用' }).waitFor()
  assert.equal((await api('/runs')).total, 2)
  assert.equal((await api('/runs/' + id)).status, 'succeeded')
  console.log('PASS error details and log hand-off without implicit retries')
}, opts)
