import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'

await withPage(async (page, api) => {
  const settings = async () => {
    await page.locator('.settings-trigger').click()
    await page.locator('#settings-updates').click()
  }
  const view = page.locator('.software-update')
  const button = (name) => view.getByRole('button', { name, exact: true })
  await settings()
  assert.match(await view.innerText(), /桌面应用/)
  assert.equal(await view.getByRole('button').count(), 0)
  const token = 'f'.repeat(64)
  await page.addInitScript(() => {
    const requests = []
    const host = Object.assign(new EventTarget(), { postMessage: (data) => requests.push(data) })
    window.chrome ??= {}
    window.chrome.webview = host
    window.updatesQA = {
      requests,
      send: (value) =>
        host.dispatchEvent(new MessageEvent('message', { data: 'update-reply:' + JSON.stringify(value) })),
    }
  })
  await page.goto(api.url)
  await page.locator('.connection i.lit').waitFor()
  const request = async (expected) =>
    page.waitForFunction((v) => window.updatesQA.requests.at(-1) === v, expected)
  const send = async (e) => page.evaluate((data) => window.updatesQA.send(data), e)
  assert.equal(
    await page.evaluate(() => window.updatesQA.requests.filter((m) => m.startsWith('update-')).length),
    0,
  )
  await settings()
  await request('update-status')
  const current = { revision: 1, canvas: '0.3.0', trainer: '0.5.0' }
  await send({ state: 'idle', current })
  await button('选择更新包').click()
  await request('update-local')
  await send({ state: 'cancelled' })
  await button('选择更新包').click()
  await send({ state: 'error', message: '更新包校验未通过' })
  assert.match(await view.innerText(), /校验未通过/)
  await button('选择更新包').click()
  const data = {
    current,
    token,
    release: { ...current, revision: 2 },
    notes: '支持在训练器内选择本地更新包。',
    dependencies: false,
    bytes: 2438123,
  }
  await send({ ...data, state: 'available', dependencies: true })
  await button('下载并准备新环境').waitFor()
  assert.match(await view.innerText(), /优先使用镜像/)
  assert.equal(
    await page.evaluate(() => window.updatesQA.requests.some((m) => m.startsWith('update-stage:'))),
    false,
  )
  await button('选择更新包').click()
  await send({ ...data, state: 'available' })
  await button('准备更新').click()
  await request('update-stage:' + token)
  await send({ state: 'progress', message: '核对更新文件' })
  assert.match(await view.innerText(), /核对更新文件/)
  await send({ ...data, state: 'ready' })
  await button('安装并重启').click()
  await button('稍后再说').click()
  for (const [width, design, theme] of [
    [1280, 'classic', 'light'],
    [740, 'minimal', 'dark'],
    [390, 'classic', 'light'],
  ]) {
    await page.setViewportSize({ width, height: 720 })
    await page.evaluate(
      ({ design, theme }) => Object.assign(document.documentElement.dataset, { design, theme }),
      { design, theme },
    )
    await page.waitForTimeout(240)
    for (const el of await page
      .locator('.settings-panel,.software-update,.settings-page .menu-tabs')
      .all()) {
      assert.ok(
        await el.evaluate((node) => node.scrollWidth <= node.clientWidth + 1),
        width + ' ' + (await el.getAttribute('class')),
      )
    }
    if (process.env.LP_SCREENSHOTS)
      await page.screenshot({ path: process.env.LP_SCREENSHOTS + '/updated-' + width + '.png' })
  }
  await button('安装并重启').click()
  await page.route('**/api/v1/runs?active=true*', (route) =>
    route.fulfill({
      json: {
        total: 1,
        paused: true,
        active: 1,
        runs: [{ id: 'hold', name: '保持训练', status: 'queued' }],
      },
    }),
  )
  await button('确认重启').click()
  await view.getByText(/队列已变化/).waitFor()
  assert.equal(
    await page.evaluate(() => window.updatesQA.requests.some((m) => m.startsWith('update-restart'))),
    false,
  )
  await page.unroute('**/api/v1/runs?active=true*')
  await button('确认重启').click()
  await request('update-restart:' + token)
  await send({ state: 'error', message: '未完成更新' })
  assert.match(await view.innerText(), /未完成更新/)
  console.log(
    'PASS in-app update controls, local archive, responsive layout, decline, queue race and restart handoff',
  )
})
