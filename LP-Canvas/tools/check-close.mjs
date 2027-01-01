import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
import { example } from '../src/flow/graph.ts'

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
  assert.ok(
    await page.evaluate(() =>
      window.closeTests.messages.some(
        (message) =>
          message ===
          'appearance-' +
            document.documentElement.dataset.design +
            '-' +
            document.documentElement.dataset.theme,
      ),
    ),
  )
  const button = (name) => prompt.getByRole('button', { name, exact: true })
  const active = () => page.evaluate(() => document.activeElement.textContent.trim())
  return { prompt, send, response, button, active }
}

async function resumeParameterPanel(browser, url) {
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    reducedMotion: 'reduce',
  })
  const page = await context.newPage()
  page.setDefaultTimeout(6000)
  try {
    const { send, response } = await desktop(page, url)
    await page.getByRole('button', { name: '展开训练面板' }).click()
    const batch = page.locator('.training-panel [data-parameter="training.batch_size"] input')
    assert.equal(await batch.inputValue(), '1')
    await batch.fill('7')
    await page.evaluate(() =>
      Object.defineProperty(document, 'hidden', { configurable: true, value: true }),
    )
    await send('park:52')
    await response('park-light:52')
    // Tray restoration creates a fresh renderer. A hash-only navigation would
    // reuse the current document and would not exercise session restoration.
    await page.goto('about:blank')
    await page.goto(url + '/#tray')
    await page.locator('.connection i.lit').waitFor()
    assert.equal(await batch.inputValue(), '7')
    const dirty = page.locator('.page-tab[aria-selected=true] .dirty')
    assert.equal(await dirty.count(), 1)
    assert.equal(await page.locator('.stage').count(), 0)
    await page.keyboard.press('Control+z')
    assert.equal(await batch.inputValue(), '1')
    assert.equal(await dirty.count(), 0)
    await page.keyboard.press('Control+y')
    assert.equal(await dirty.count(), 1)
    // Another launch can request the lightweight monitor while the editor
    // is covered by Settings. Ask now and keep the original page on cancel.
    await page.locator('.settings-trigger').click()
    const stay = page.getByRole('button', { name: '留在画布', exact: true })
    await send('monitor')
    await stay.waitFor({ timeout: 2000 })
    await send('monitor')
    assert.equal(await stay.count(), 1)
    await stay.click()
    assert.equal(await page.locator('dialog[open]').count(), 0)
    assert.equal(await page.locator('.return-board').count(), 1)
    await page.locator('.return-board').click()
    assert.equal(await page.locator('.run-panel').count(), 0)
    assert.equal(await batch.inputValue(), '7')
    assert.ok(!(await page.evaluate(() => window.closeTests.messages)).includes('monitor-light'))
    console.log('PASS external monitor request visible over Settings and cancel keeps current editor')
    await page.locator('.settings-trigger').click()
    await send('monitor')
    const confirm = page.getByRole('button', { name: '保存草稿并切换', exact: true })
    await confirm.evaluate((button) => {
      button.click()
      button.click()
    })
    await response('monitor-light')
    assert.equal(
      await page.evaluate(() => window.closeTests.messages.filter((m) => m === 'monitor-light').length),
      1,
    )
    await page.locator('.return-board').click()
    await checkPageStrip(page)
    console.log(
      'PASS desktop bridge commits a focused panel field and restores panel and undo after parking',
    )
  } finally {
    await context.close()
  }
}

async function checkPageStrip(page) {
  const input = page.locator('input[type=file]').first()
  const tabs = page.locator('.workflow-page')
  for (let i = 1; i <= 9; i++) {
    const flow = example()
    flow.name = 'MOSS 图像风格微调 · 第 ' + i + ' 版 · 多分支的长名称'
    flow.nodes.push({
      ...flow.nodes.find((n) => n.kind === 'train'),
      id: 'train_copy',
      label: '训练目标名称很长的备用训练分支',
    })
    await input.setInputFiles({
      name: 'page.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(flow)),
    })
    await tabs.nth(i).waitFor()
  }
  for (const width of [1366, 1101, 961, 960, 640, 581, 500, 360, 320]) {
    await page.setViewportSize({ width, height: 680 })
    await page.locator('.page-tab[aria-selected=true]').press('Home')
    await page.locator('.page-tab[aria-selected=true]').press('End')
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))))
    const valid = await page.evaluate(() => {
      const rect = (sel) => document.querySelector(sel).getBoundingClientRect()
      const menu = rect('.flowname')
      const save = rect('.quick-save')
      const list = rect('.page-list')
      const tab = rect('.workflow-page.current')
      const target = rect('.choose-target')
      const name = document.querySelector('.flowname span')
      const visible = name.clientWidth > 0 && name.scrollWidth <= name.clientWidth + 1
      return (
        menu.width >= 32 &&
        (visible || rect('.flowname .menu-icon').width > 0) &&
        (!save.width || menu.right <= save.left) &&
        tab.left >= list.left - 1 &&
        tab.right <= list.right + 1 &&
        rect('.page-tab[aria-selected=true] .page-name').width > 37 &&
        target.width >= (innerWidth >= 500 ? 96 : 52) &&
        rect('.window-exit').right <= innerWidth + 1
      )
    })
    assert.ok(valid, 'Desktop menu, selected page or target squeezed at ' + width)
  }
  console.log('PASS multi-target workflow tabs keep the desktop menu, save and window controls reachable')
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
    assert.equal(await page.locator('.block').count(), 8)
    assert.ok(await largeEnough(plus))
    await plus.tap()
    await page.waitForFunction(() => document.querySelectorAll('.block').length === 9)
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
      for (const status of ['202:201:active', '202:201:paused', '0:0:offline']) {
        const id = ++serial
        await send(`confirm-exit:${id}:${status}:`)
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
    assert.equal(await page.locator('.block').count(), 9)
    assert.deepEqual(errors, [])
  } finally {
    await page.close()
  }
  console.log('PASS touch preview, single add, 44px controls and 15 close cycles on small screens')
}

// A backdrop used to eat the first title-bar click, silently discarding
// a pending edit. Click real coordinates rather than invoking a handler.
await withPage(async (page, server) => {
  const { send, response, prompt, button } = await desktop(page, server.url)
  const frame = page.locator('.topbar .window-exit')
  const messages = () => page.evaluate(() => window.closeTests.messages.slice())
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await send('maximized')
  const beforeCorner = (await messages()).length
  // Hold the click beyond the 130ms pressed animation at the last pixel.
  await page.mouse.click(page.viewportSize().width - 1, 0, { delay: 160 })
  assert.deepEqual((await messages()).slice(beforeCorner), ['window-close'])
  await send('restored')
  await page.emulateMedia({ reducedMotion: 'reduce' })
  for (const width of [1440, 1040, 640]) {
    await page.setViewportSize({ width, height: 720 })
    const narrow = width <= 1100
    const rail = page.locator('.rail-toggle')
    if (narrow) await rail.click()
    const { x, y, width: w, height: h } = await frame.boundingBox()
    for (const [dx, dy] of [
      [w / 2, h / 2],
      [w - 2, 2],
      [w - 2, h / 2],
    ]) {
      const before = (await messages()).length
      await page.mouse.click(x + dx, y + dy)
      assert.deepEqual((await messages()).slice(before), ['window-close'], `X at ${width}px, ${dx}/${dy}`)
      assert.equal(await page.locator('.nav-shade').count(), Number(narrow))
    }
    if (narrow) await rail.click()
  }
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.getByRole('button', { name: '新建工作流', exact: true }).click()
  const title = page.getByRole('textbox', { name: '新工作流名称' })
  await title.fill('保留这个名字')
  let id = 150
  for (const [width, height] of [
    [1440, 900],
    [1050, 720],
    [640, 440],
    [1536, 864],
  ]) {
    await page.setViewportSize({ width, height })
    await send(width === 1536 ? 'maximized' : 'restored')
    await page.waitForFunction(() => {
      const b = document.querySelector('.topbar .window-exit').getBoundingClientRect()
      const d = document.querySelector('dialog[open]').getBoundingClientRect()
      const top = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2)
      return d.y >= b.bottom && !!top?.closest('.dialog-frame .window-exit')
    })
    const b = await frame.boundingBox()
    const before = (await messages()).filter((x) => x === 'window-close').length
    await page.mouse.click(b.x + b.width / 2, b.y + b.height / 2)
    assert.equal((await messages()).filter((x) => x === 'window-close').length, before + 1)
    await send('check-exit:' + ++id)
    await response('close-check:' + id)
    await send('save-exit:' + id)
    await response('close-unsaved:' + id)
    await send('dismiss-close:' + id)
    assert.equal(await title.inputValue(), '保留这个名字')
  }
  await send('check-exit:155')
  await send('confirm-exit:155:1:1:paused:一项排队任务')
  await response('close-shown:155')
  await button('取消').click()
  await response('close-cancel:155')
  assert.equal(await title.inputValue(), '保留这个名字')
  await send('dismiss-close:155')
  await page.keyboard.press('Escape')
  await title.waitFor({ state: 'detached' })
  await page.locator('.panel-toggle').click()
  let release
  const pause = new Promise((resolve) => {
    release = resolve
  })
  await page.route('**/api/v1/queue', async (route) => {
    await pause
    await route.continue()
  })
  try {
    const request = page.waitForRequest('**/api/v1/queue')
    await page.getByTitle('暂停出队，不影响当前训练').click()
    await request
    await frame.click()
    await send('check-exit:156')
    await response('close-wait:156')
    const waiting = page.locator('dialog.exit-wait[open]')
    await waiting.getByText('取消退出').click()
    await response('close-cancel:156')
    await send('dismiss-close:156')
    await frame.click()
    await send('check-exit:157')
    await response('close-wait:157')
    await waiting.waitFor()
    await send('dismiss-close:156')
    await waiting.waitFor()
    release()
    await response('close-check:157')
    await waiting.waitFor({ state: 'detached' })
    assert(!(await messages()).includes('close-check:156'))
    // A fresh queue confirmation is required even if it used to be idle.
    await send('confirm-exit:157:2:2:paused:队列已变更')
    await response('close-shown:157')
    assert.equal(await prompt.count(), 1)
    assert(!(await messages()).includes('close-ready:157'))
    await button('取消').click()
    await response('close-cancel:157')
    await send('dismiss-close:157')
    await send('check-exit:158')
    await response('close-check:158')
    await send('save-exit:158')
    await response('close-ready:158')
    assert(!(await messages()).some((m) => m.startsWith('close-shutdown:')))
  } finally {
    release()
  }
  console.log(
    'PASS single-click title bar over modal, unsaved edit, pending action cancel, automatic queue recheck',
  )
})

await withPage(async (page, server, browser) => {
  const posts = []
  page.on('request', (r) => {
    if (r.method() === 'POST') posts.push(new URL(r.url()).pathname)
  })
  const { prompt, send, response, button, active } = await desktop(page, server.url)
  await page.getByRole('button', { name: '关闭窗口', exact: true }).click()
  await response('window-close')
  for (const bad of [
    'confirm-exit:0:1:0:active',
    'confirm-exit:1:1:2:active',
    'confirm-exit:1:0:0:active',
    'confirm-exit:1:0:0:pause',
    'confirm-exit:3:<html>:4:active',
  ])
    await send(bad)
  assert.equal(await prompt.count(), 0)
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await send('confirm-exit:1:3:2:active:执行中  风格 A  ·  排队  MOSS:02、Krea 2')
  await response('close-shown:1')
  assert.equal(await active(), '取消')
  assert.deepEqual(await prompt.locator('.queue-summary strong').allTextContents(), ['1', '2'])
  assert.equal(await prompt.getAttribute('aria-label'), '退出应用和服务')
  await prompt.getByText(/最小化后训练会继续/).waitFor()
  assert.equal(await button('仅关闭窗口').count(), 0)
  assert.ok((await prompt.locator('.job-names').textContent()).includes('MOSS:02'))
  await send('confirm-exit:2:10:0:active:')
  await send('dismiss-close:2')
  assert.equal(await prompt.count(), 1)
  await page.waitForTimeout(250)
  await page.screenshot({ path: 'local/closing-active.png' })
  await page.keyboard.press('Enter')
  await response('close-cancel:1')
  assert.equal(await prompt.count(), 0)
  await send('confirm-exit:3:2:2:paused:')
  await prompt.getByText('队列已暂停', { exact: true }).waitFor()
  await prompt.getByText(/下次启动后需手动恢复队列/).waitFor()
  await prompt.getByText(/最小化不会改变队列状态/).waitFor()
  assert.deepEqual(await prompt.locator('.queue-summary strong').allTextContents(), ['0', '2'])
  await page.keyboard.press('Escape')
  await response('close-cancel:3')
  await send('confirm-exit:4:1:0:active:')
  await button('最小化到托盘').click()
  await response('close-tray:4')
  await send('confirm-exit:5:2:1:active:')
  await button('停止并退出').click()
  await response('close-shutdown:5')
  await send('save-exit:5')
  await response('close-ready:5')
  for (const type of ['busy', 'idle']) {
    await send('service-closing:' + type)
    const wait = page.locator('dialog.exit-progress[open]')
    await wait.waitFor()
    assert.equal(await wait.getAttribute('aria-busy'), 'true')
    await page.keyboard.press('Escape')
    assert.equal(await wait.count(), 1)
    await send('service-close-failed')
    await wait.waitFor({ state: 'detached' })
  }
  await page.getByRole('button', { name: '模型管理', exact: true }).click()
  await page.getByRole('button', { name: '手动添加模型', exact: true }).click()
  const entry = page.locator('.entry-form')
  const title = entry.getByLabel('名称', { exact: true })
  await title.fill('未保存的模型')
  await send('confirm-exit:6:1:0:active:')
  await button('取消').click()
  await response('close-cancel:6')
  assert.equal(await title.inputValue(), '未保存的模型')
  await send('confirm-exit:7:1:0:active:')
  await button('停止并退出').click()
  await response('close-shutdown:7')
  await send('save-exit:7')
  await response('close-unsaved:7')
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.evaluate(() => (document.documentElement.dataset.theme = 'dark'))
  for (const [id, state] of [
    [8, 'offline'],
    [9, 'changed'],
    [10, 'active'],
  ]) {
    await send(
      'confirm-exit:' +
        id +
        ':' +
        (id === 10 ? 1 : 0) +
        ':0:' +
        state +
        (id === 10 ? ':' + '任务'.repeat(72) : ':'),
    )
    await response('close-shown:' + id)
    if (id !== 10) {
      assert.equal(await prompt.locator('.queue-summary').count(), 0)
      assert.equal(await button('停止并退出').count(), 0)
      assert.equal(await button('关闭失效窗口').count(), 1)
    }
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
  await send('confirm-exit:11:3:2:paused:')
  await prompt.getByText(/尽量保存检查点/).waitFor()
  await prompt.getByRole('button', { name: '关闭对话框', exact: true }).click()
  await response('close-cancel:11')
  await send('confirm-exit:12:3:3:active:')
  await response('close-shown:12')
  await page.mouse.click(4, 4)
  await response('close-cancel:12')
  for (const [id, name, choice, reply] of [
    [13, '创建量化副本', '取消', 'cancel'],
    [14, '本机测速', '最小化到托盘', 'tray'],
    [15, '生图采样', '停止并退出', 'shutdown'],
  ]) {
    await send(`confirm-exit:${id}:0:0:operation:${name}`)
    await response('close-shown:' + id)
    assert.equal(await active(), '取消')
    assert.equal(await prompt.locator('h2').last().innerText(), '正在' + name)
    assert.equal(await prompt.locator('.queue-summary,.job-names').count(), 0)
    assert.equal(await button('关闭失效窗口').count(), 0)
    await button(choice).click()
    await response('close-' + reply + ':' + id)
    await prompt.waitFor({ state: 'detached' })
  }
  assert.equal(await title.inputValue(), '未保存的模型')
  assert.deepEqual(
    posts.filter((p) => /\/(service\/shutdown|runs|queue)(\/|$)/.test(p)),
    [],
  )
  await resumeParameterPanel(browser, server.url)
  await smallTouchWindow(browser, server.url)
  console.log(
    'PASS safe default, status variants, duplicate prompt, tray, close, unsaved editor, theme, compact widths and no mutations',
  )
})

// A browser has no desktop bridge. It must send exactly the operation that
// appeared during the review, even if the training queue itself was empty.
await withPage(async (page) => {
  const operation = { id: 'b'.repeat(32), name: '创建量化副本' }
  const sent = []
  await page.route('**/api/v1/runs?active=true&limit=100', (route) =>
    route.fulfill({ json: { total: 0, active: 0, runs: [], paused: false, operation } }),
  )
  await page.route('**/api/v1/service/shutdown', (route) => {
    sent.push(route.request().postDataJSON())
    return route.fulfill({ status: 409, json: { error: { message: '操作已变化，请重新确认' } } })
  })
  const settings = page.locator('.service-settings')
  const button = (name) => settings.getByRole('button', { name, exact: true })
  const review = async () => {
    await page.locator('.connection').click()
    await button('退出服务').click()
    await settings.getByText(/正在创建量化副本/).waitFor()
    assert.equal(await button('确认退出服务').count(), 0)
  }
  await review()
  await button('取消').click()
  assert.equal(sent.length, 0)
  await review()
  await button('正常停止并退出服务').click()
  await settings.getByText(/操作已变化/).waitFor()
  assert.deepEqual(sent, [{ ids: [], queued: 0, operation_id: operation.id, confirm: true }])
  await button('退出服务').waitFor()
  console.log(
    'PASS browser reviews background work, forwards only reviewed ID and does not retry on conflict',
  )
})
