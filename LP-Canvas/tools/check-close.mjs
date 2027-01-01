import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'

// Native WM_CLOSE, the tray and fresh service counts are covered separately
// on an isolated Windows desktop. Here we exercise the production Vue bridge.
async function desktop(page, url) {
  await page.addInitScript(() => {
    const messages = []
    const host = Object.assign(new EventTarget(), { postMessage: (data) => messages.push(data) })
    window.chrome ??= {}
    window.chrome.webview = host
    window.closeTests = {
      messages,
      send: (data) => host.dispatchEvent(new MessageEvent('message', { data })),
    }
  })
  await page.goto(url)
  await page.locator('.connection i.lit').waitFor()
  const prompt = page.locator('dialog.close-dialog[open]')
  const send = (message) => page.evaluate((message) => window.closeTests.send(message), message)
  const response = async (expected) =>
    page.waitForFunction((expected) => window.closeTests.messages.at(-1) === expected, expected)
  const button = (name) => prompt.getByRole('button', { name, exact: true })
  const active = () => page.evaluate(() => document.activeElement.textContent.trim())
  return { prompt, send, response, button, active }
}

async function smallTouchWindow(browser, url) {
  const page = await browser.newPage({
    viewport: { width: 375, height: 650 },
    reducedMotion: 'reduce',
    hasTouch: true,
  })
  page.setDefaultTimeout(8000)
  const errors = []
  page.on('pageerror', (err) => errors.push(err))
  try {
    const { prompt, send, response, active } = await desktop(page, url)
    await page.getByTitle('打开节点库').tap()
    const model = page.locator('.library [data-kind=model]')
    const plus = model.locator('.choice-add')
    const largeEnough = (buttons) =>
      buttons.evaluateAll(
        (items) => items.length && items.every((el) => el.offsetWidth >= 44 && el.offsetHeight >= 44),
      )
    await model.locator('.choice-name').tap()
    await model.locator('.node-note').waitFor()
    assert.equal(await page.locator('.block').count(), 6)
    assert.ok(await largeEnough(plus))
    await plus.tap()
    await page.waitForFunction(() => document.querySelectorAll('.block').length === 7)
    await page.evaluate(() => (document.documentElement.dataset.theme = 'dark'))
    let serial = 0
    for (const [width, height] of [
      [320, 480],
      [375, 568],
      [425, 562],
      [480, 400],
      [900, 490],
    ]) {
      await page.setViewportSize({ width, height })
      for (const status of ['202:201:active', '202:201:paused', '0:0:unknown']) {
        const id = ++serial
        await send(`confirm-close:${id}:${status}`)
        await response('close-shown:' + id)
        assert.equal(await active(), '取消')
        assert.ok(await largeEnough(prompt.locator('button')))
        assert.ok(
          await prompt.evaluate((dialog) =>
            [dialog, ...dialog.querySelectorAll('footer,button,.queue-summary')].every((el) => {
              const box = el.getBoundingClientRect()
              return (
                el.scrollWidth <= el.clientWidth + 1 &&
                box.right <= innerWidth + 1 &&
                box.bottom <= innerHeight + 1
              )
            }),
          ),
        )
        if (width === 375 && status.endsWith('paused'))
          await page.screenshot({ path: 'local/closing-paused-mobile.png' })
        await page.keyboard.press('Escape')
        await response('close-cancel:' + id)
      }
    }
    assert.equal(await page.locator('.block').count(), 7)
    assert.deepEqual(errors, [])
  } finally {
    await page.close()
  }
  console.log('PASS touch preview, single add, 44px controls and 15 close cycles on small screens')
}

await withPage(async (page, server, browser) => {
  const posts = []
  page.on('request', (r) => {
    if (r.method() === 'POST') posts.push(new URL(r.url()).pathname)
  })
  const { prompt, send, response, button, active } = await desktop(page, server.url)
  await page.getByRole('button', { name: '关闭窗口', exact: true }).click()
  await response('window-close')
  for (const bad of [
    'confirm-close:0:1:0:active',
    'confirm-close:1:1:2:active',
    'confirm-close:1:0:0:active',
    'confirm-close:1:0:0:pause',
    'confirm-close:3:<html>:4:active',
  ])
    await send(bad)
  assert.equal(await prompt.count(), 0)
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await send('confirm-close:1:3:2:active')
  await response('close-shown:1')
  assert.equal(await active(), '取消')
  assert.deepEqual(await prompt.locator('.queue-summary strong').allTextContents(), ['1', '2'])
  await send('confirm-close:2:10:0:active')
  await send('dismiss-close:2')
  assert.equal(await prompt.count(), 1)
  await page.waitForTimeout(250)
  await page.screenshot({ path: 'local/closing-active.png' })
  await page.keyboard.press('Enter')
  await response('close-cancel:1')
  assert.equal(await prompt.count(), 0)
  await send('confirm-close:3:2:2:paused')
  await prompt.getByText('队列已暂停', { exact: true }).waitFor()
  await prompt.getByText(/恢复队列后，任务才会开始/).waitFor()
  assert.deepEqual(await prompt.locator('.queue-summary strong').allTextContents(), ['0', '2'])
  await page.keyboard.press('Escape')
  await response('close-cancel:3')
  await send('confirm-close:4:1:0:active')
  await button('最小化到托盘').click()
  await response('close-tray:4')
  await send('confirm-close:5:2:1:active')
  await button('仅关闭窗口').click()
  await response('close-accept:5')
  await send('close')
  await response('close-ready')
  await page.getByRole('button', { name: '模型管理', exact: true }).click()
  await page.getByRole('button', { name: '新建模型', exact: true }).click()
  const entry = page.locator('.entry-form')
  const title = entry.getByLabel('名称', { exact: true })
  await title.fill('未保存的模型')
  await send('confirm-close:6:1:0:active')
  await button('取消').click()
  await response('close-cancel:6')
  assert.equal(await title.inputValue(), '未保存的模型')
  await send('confirm-close:7:1:0:active')
  await button('仅关闭窗口').click()
  await response('close-accept:7')
  await send('close')
  await response('unsaved')
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.evaluate(() => (document.documentElement.dataset.theme = 'dark'))
  for (const [id, state] of [
    [8, 'unknown'],
    [9, 'changed'],
    [10, 'stopping'],
  ]) {
    await send('confirm-close:' + id + ':' + (id === 10 ? 1 : 0) + ':0:' + state)
    await response('close-shown:' + id)
    if (id !== 10) assert.equal(await prompt.locator('.queue-summary').count(), 0)
    for (const width of [1440, 640, 375, 320]) {
      await page.setViewportSize({ width, height: 660 })
      assert.ok(
        await prompt.evaluate((el) =>
          [el, ...el.querySelectorAll('footer,.modal-content,button')].every(
            (x) => x.scrollWidth <= x.clientWidth + 1 && x.getBoundingClientRect().right <= innerWidth + 1,
          ),
        ),
      )
      if (id === 8 && width === 640) await page.screenshot({ path: 'local/closing-unknown.png' })
    }
    await send('dismiss-close:' + id)
    await prompt.waitFor({ state: 'detached' })
  }
  // Closing the reminder itself always means cancel, including backdrop clicks.
  await page.setViewportSize({ width: 1320, height: 840 })
  await send('confirm-close:11:3:2:paused')
  await prompt.getByText(/当前任务会继续执行/).waitFor()
  await prompt.getByRole('button', { name: '关闭对话框', exact: true }).click()
  await response('close-cancel:11')
  await send('confirm-close:12:3:3:active')
  await response('close-shown:12')
  await page.mouse.click(4, 4)
  await response('close-cancel:12')
  assert.equal(await title.inputValue(), '未保存的模型')
  assert.deepEqual(
    posts.filter((p) => /\/(service\/shutdown|runs|queue)(\/|$)/.test(p)),
    [],
  )
  await smallTouchWindow(browser, server.url)
  console.log(
    'PASS safe default, status variants, duplicate prompt, tray, close, unsaved editor, theme, compact widths and no mutations',
  )
})
