import { captureSave } from './save-picker.mjs'
import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'

await withPage(async (page, server) => {
  const button = (name) => page.getByRole('button', { name, exact: true })
  const tab = (name) => page.getByRole('tab', { name, exact: true })
  const style = (name) =>
    page.getByRole('group', { name: '界面风格' }).getByRole('button', { name, exact: true })
  const assertStyle = async (design, gridVisible = true) => {
    const modern = design === 'minimal'
    assert.equal(await page.locator('html').getAttribute('data-design'), design)
    assert.equal(await style(modern ? '简约' : '经典').getAttribute('aria-pressed'), 'true')
    assert.equal(await style(modern ? '经典' : '简约').getAttribute('aria-pressed'), 'false')
    assert.equal(
      await page
        .locator('.stage .block')
        .first()
        .evaluate((el) => getComputedStyle(el).borderRadius),
      modern ? '16px' : '0px',
    )
    const pattern = await page.locator('.stage').evaluate((el) => getComputedStyle(el).backgroundImage)
    if (gridVisible) assert.match(pattern, modern ? /^radial-gradient/ : /^linear-gradient/)
    else assert.equal(pattern, 'none')
  }
  const files = page.locator('.flowname')
  const settings = button('设置')
  const grid = page.getByRole('checkbox', { name: '显示网格' })
  const minimap = page.getByRole('checkbox', { name: '显示工作流缩略图' })
  const name = page.getByLabel('工作流名称', { exact: true })
  const focused = async (el) => assert.ok(await el.evaluate((node) => node === document.activeElement))
  const selected = async (label) => assert.equal(await tab(label).getAttribute('aria-selected'), 'true')
  const press = (key) => page.keyboard.press(key)
  const checkBounds = async (selector) => {
    const missed = await page.locator(selector).evaluateAll((elements) =>
      elements
        .filter((el) => {
          const box = el.getBoundingClientRect()
          return (
            box.left < 0 ||
            box.right > innerWidth ||
            box.top < 0 ||
            box.bottom > innerHeight ||
            el.scrollWidth > el.clientWidth + 1
          )
        })
        .map((el) => el.className),
    )
    assert.deepEqual(missed, [], 'Layout outside the viewport at width ' + page.viewportSize().width)
  }
  const baseline = await page.locator('.block').count()
  let lookups = 0
  page.on('request', (request) => {
    if (new URL(request.url()).pathname === '/api/v1/resources') lookups++
  })
  assert.equal(await page.locator('.topbar .connection, .topbar .themes, .topbar .save').count(), 0)
  assert.equal(await page.locator('.bar .connection i.lit').count(), 1)
  await page.screenshot({ path: 'local/menu-header.png' })
  const rail = page.locator('.nav-rail')
  assert.equal(await page.title(), 'LP-LatentPilot · 训练工作流')
  assert.equal(await rail.locator('.brand strong').innerText(), 'LP-LatentPilot')
  await checkBounds('.nav-rail .brand')
  const width = async (el) => (await el.boundingBox()).width
  assert.equal(await page.locator('.topbar .settings-trigger,.window-commands').count(), 0)
  const keycaps = async (root) => root.locator('.keycap').allTextContents()
  assert.deepEqual(await keycaps(settings), ['Ctrl', ','])
  const w0 = await width(rail)
  await button('折叠侧边栏').click()
  assert.ok((await width(rail)) < w0 * 0.5)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await button('展开侧边栏').click()
  assert.equal(await width(rail), w0)
  const board = await page.locator('.stage').elementHandle()
  for (const name of ['模型管理', '数据集管理', '工作流管理']) {
    await button(name).click()
    await page.getByRole('region', { name, exact: true }).waitFor()
    assert.equal(await button(name).getAttribute('aria-current'), 'page')
    assert.equal(await page.locator('.editing-deck').evaluate((n) => n.inert), true)
    await press('Delete')
    assert.equal(await page.locator('.block').count(), baseline)
  }
  await press('Escape')
  await board.waitForElementState('visible')
  await button('训练队列').click()
  await page.locator('.run-panel').waitFor()
  await button('训练画布').click()
  assert.equal(await page.locator('.run-panel').count(), 0)
  assert.equal(await board.evaluate((el) => el === document.querySelector('.stage')), true)
  lookups = 0
  await settings.click()
  const preferences = page.getByRole('region', { name: '设置', exact: true })
  await preferences.waitFor()
  assert.equal(await page.locator('dialog[open]').count(), 0)
  assert.equal(await settings.getAttribute('aria-current'), 'page')
  assert.ok(await settings.evaluate((el) => el.closest('.nav-tail') !== null))
  assert.equal(await page.locator('.editing-deck').evaluate((el) => el.inert), true)
  assert.equal(await page.locator('.device-summary').count(), 0)
  await selected('外观')
  assert.ok(await grid.isChecked())
  assert.ok(await minimap.isChecked())
  await assertStyle('classic')
  const firstCard = await page.locator('.stage .block').first().elementHandle()
  const view = await firstCard.evaluate((el) => el.style.transform)
  await style('简约').click()
  await assertStyle('minimal')
  assert.ok((await grid.isChecked()) && (await minimap.isChecked()))
  await button('跟随系统').click()
  await page.emulateMedia({ colorScheme: 'dark' })
  await page.locator('html[data-theme="dark"]').waitFor()
  await style('经典').click()
  await assertStyle('classic')
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark')
  await style('简约').click()
  assert.ok(await board.evaluate((el) => el === document.querySelector('.stage')))
  assert.ok(await firstCard.evaluate((el) => el.isConnected))
  assert.equal(await firstCard.evaluate((el) => el.style.transform), view)
  await page.screenshot({ path: 'local/menu-appearance.png' })
  await page.emulateMedia({ colorScheme: 'light' })
  await page.locator('html[data-theme="light"]').waitFor()
  await grid.uncheck()
  await minimap.uncheck()
  await tab('外观').focus()
  await press('ArrowLeft')
  await selected('快捷键')
  await focused(tab('快捷键'))
  assert.deepEqual(
    await keycaps(page.locator('.shortcuts div').filter({ hasText: '打开工作流页签菜单' })),
    ['Shift', 'F10'],
  )
  assert.deepEqual(await keycaps(page.locator('.shortcuts div').filter({ hasText: '取消分组' })), [
    'Ctrl',
    'Shift',
    'G',
  ])
  await press('Delete')
  await press('Escape')
  await focused(settings)
  await preferences.waitFor({ state: 'hidden' })
  assert.equal(lookups, 0, 'Display preferences should not query resources')
  await button('模型管理').click()
  await settings.click()
  await button('返回模型管理').click()
  await page.getByRole('region', { name: '模型管理', exact: true }).waitFor()
  await press('Escape')
  assert.equal(await page.locator('.block').count(), baseline)
  await page.reload()
  await page.locator('.bar .connection i.lit').waitFor()
  assert.equal(await page.locator('.hud.mini').count(), 0)
  assert.equal(await page.locator('.stage').evaluate((el) => getComputedStyle(el).backgroundImage), 'none')
  const zoom = page.locator('[title="恢复 100%"]')
  const initial = await zoom.innerText()
  await button('放大').click()
  assert.notEqual(await zoom.innerText(), initial)
  await page.locator('.stage').click({ button: 'right', position: { x: 12, y: 12 } })
  await page.getByPlaceholder('搜索兼容节点').waitFor()
  await files.click()
  assert.equal(await page.locator('.port-menu').count(), 0)
  await press('Control+,')
  assert.equal(await page.locator('.file-menu').count(), 0)
  assert.equal(await button('跟随系统').getAttribute('aria-pressed'), 'true')
  await assertStyle('minimal', false)
  await style('经典').click()
  await assertStyle('classic', false)
  assert.equal(await minimap.isChecked(), false)
  await grid.check()
  await minimap.check()
  await page.locator('.hud.mini').waitFor({ state: 'attached' })
  assert.match(
    await page.locator('.stage').evaluate((el) => getComputedStyle(el).backgroundImage),
    /gradient/,
  )
  await tab('资源与服务').click()
  await button('导出诊断').waitFor()
  await button('返回画布').click()
  await page.locator('.hud.mini').waitFor()
  await page.locator('.bar .connection').click()
  await selected('资源与服务')
  await button('退出服务').click()
  await focused(button('取消'))
  await button('取消').click()
  await focused(page.locator('.connection'))

  // A long queue stays within the service settings page. Dismissing it does not send a shutdown.
  const preview = /\/api\/v1\/runs\?active=true&limit=100(?:&offset=\d+)?$/
  const jobs = Array.from({ length: 103 }, (_, i) => ({
    id: 'test-' + i,
    name: 'x'.repeat(135),
    status: 'queued',
  }))
  let changePage = true
  await page.route(preview, (route) => {
    const offset = Number(new URL(route.request().url()).searchParams.get('offset'))
    const total = changePage && offset ? jobs.length - 1 : jobs.length
    return route.fulfill({
      json: { total, active: total, paused: true, runs: jobs.slice(offset, offset + 100) },
    })
  })
  await page.setViewportSize({ width: 320, height: 568 })
  await page.locator('.connection').click()
  await button('退出服务').click()
  await page.getByText('活动任务已变化，请重新检查退出清单').waitFor()
  assert.equal(await button('正常停止并退出服务').count(), 0)
  changePage = false
  await button('退出服务').click()
  await button('正常停止并退出服务').waitFor()
  assert.equal(await page.locator('.service-jobs li').count(), jobs.length)
  await checkBounds('.settings-page,.settings-panel,.service-jobs')
  await focused(button('取消'))
  await press('Escape')
  await page.unroute(preview)
  await page.setViewportSize({ width: 1440, height: 900 })

  await files.click()
  await page.screenshot({ path: 'local/menu-templates.png' })
  await press('Escape')
  await files.focus()
  await press('Enter')
  await press('ArrowDown')
  await focused(name)
  const active = page.locator('.page-tab[aria-selected=true]')
  const original = await active.innerText()
  await name.fill('撤销改名')
  await press('Escape')
  await focused(files)
  assert.equal(await active.innerText(), original)
  await files.click()
  await name.fill('自定义项目')
  await press('Control+s')
  const saveForm = page.locator('.entry-form')
  assert.equal(await saveForm.getByLabel('名称', { exact: true }).inputValue(), '自定义项目')
  await saveForm.getByRole('button', { name: '保存', exact: true }).click()
  await saveForm.waitFor({ state: 'detached' })
  const readSaved = await captureSave(page)
  await files.click()
  await page.locator('.export-workflow').click()
  const file = await readSaved()
  assert.equal(file.name, '自定义项目.lpflow.json')
  const exported = JSON.parse(file.content)
  assert.equal(exported.name, '自定义项目')
  for (const key of ['theme', 'design', 'grid', 'minimap']) assert.ok(!(key in exported))
  await files.click()
  await name.fill('长工作流名'.repeat(7))
  await name.press('Enter')
  assert.equal(await page.locator('.file-menu').count(), 0)
  await active.getByText('长工作流名'.repeat(7)).waitFor()
  await files.click()
  const filter = page.getByLabel('筛选模板', { exact: true })
  const sectionNames = () => page.locator('.workflow-list .template-heading').allTextContents()
  assert.deepEqual(await sectionNames(), ['MOSS-Image', 'Anima', 'Krea 2'])
  const cards = page.locator('.workflow-list .template-choices button')
  const titles = () => cards.evaluateAll((items) => items.map((item) => item.getAttribute('aria-label')))
  const all = await titles()
  assert.deepEqual(
    await cards.locator('strong').allTextContents(),
    Array(3).fill(['快速试训', '常规训练', 'Slider LoRA']).flat(),
  )
  const base = page.getByRole('radio', { name: 'Base', exact: true })
  const sft = page.getByRole('radio', { name: 'SFT', exact: true })
  assert.ok(await base.isChecked())
  await base.press('ArrowRight')
  await focused(sft)
  assert.ok(await sft.isChecked())
  assert.deepEqual((await titles()).slice(0, 3), [
    'MOSS-Image SFT · 快速试训',
    'MOSS-Image SFT · 常规训练',
    'MOSS-Image SFT · Slider LoRA',
  ])
  await sft.press('ArrowLeft')
  await focused(base)
  const extra = page.locator('.workflow-picker .more-examples')
  await extra.click()
  assert.equal(await extra.getAttribute('aria-expanded'), 'true')
  assert.ok((await titles()).includes('MOSS 分件训练'))
  await extra.click()
  const checkList = async () => {
    assert.equal(await page.locator('.tier-filter').count(), 0)
    assert.deepEqual(await titles(), all)
    assert.ok(await cards.evaluateAll((items) => items.every((b) => b.scrollWidth <= b.clientWidth + 1)))
  }
  assert.equal(all.length, 9)
  assert.equal(new Set(all).size, all.length)
  assert.ok(all.every((title) => !/(24|16|8|4) GB|低显存/.test(title)))
  await checkList()
  await page.locator('.workflow-picker').screenshot({ path: 'local/template-menu-all.png' })
  await filter.fill('MOSS · 16 GB Muon')
  assert.deepEqual(await titles(), ['MOSS-Image Base · 常规训练'])
  assert.match(
    await page.locator('.workflow-picker .template-hint').innerText(),
    /训练加速.*显存档位.*16 GB/,
  )
  await filter.fill('Krea 2 4GB')
  assert.deepEqual(await titles(), ['Krea 2 RAW · 快速试训'])
  await filter.fill('Krea 2 RAW · 16 GB')
  assert.deepEqual(await titles(), ['Krea 2 RAW · 快速试训'])
  assert.equal(await page.locator('.workflow-picker .template-hint').count(), 0)
  await filter.fill('找不到模板')
  await button('清空筛选').click()
  assert.deepEqual(await titles(), all)
  await filter.fill('续训')
  assert.deepEqual(await page.locator('.workflow-list button').allTextContents(), ['从已有保存点继续'])
  await filter.fill('不存在的模板')
  await filter.press('Enter')
  assert.equal(await cards.count(), 0)
  for (const text of ['ＫＲＥＡ２', 'krea-2', 'krea2', 'Krea 2']) {
    await filter.fill(text)
    assert.match(await page.locator('.workflow-list').innerText(), /Krea 2/)
  }
  await filter.fill('anima')
  assert.deepEqual(await sectionNames(), ['Anima'])
  assert.match(await page.locator('.workflow-list').innerText(), /Anima/)
  await filter.fill('MOSS · Muon 50 轮')
  assert.deepEqual(await titles(), ['MOSS-Image Base · 常规训练'])
  assert.match(await cards.first().getAttribute('title'), /Muon/)
  await filter.fill('lokr 对照')
  await filter.press('Enter')
  await page.locator('.choose-target').waitFor()
  assert.equal(await page.locator('.file-menu').count(), 0)
  await files.click()
  await tab('最近草稿').click()
  await page.getByLabel('筛选最近草稿').fill('长工作流名')
  await page.locator('.workflow-list time').waitFor()
  assert.deepEqual(await sectionNames(), [])
  await press('Escape')

  for (const [width, height] of [
    [320, 568],
    [360, 720],
    [601, 410],
    [900, 580],
    [960, 600],
    [1366, 768],
  ]) {
    await page.setViewportSize({ width, height })
    if (width === 360) {
      await button('展开侧边栏').click()
      await checkBounds('.nav-rail,.rail-toggle')
      await press('Escape')
      await button('展开侧边栏').waitFor()
    }
    await files.click()
    await checkBounds('.file-menu,.topbar,.bar,.menu-tabs')
    await checkList()
    // The list scrolls vertically inside the menu. Its last option must still
    // be reachable even when the whole catalogue is taller than the viewport.
    await cards.last().scrollIntoViewIfNeeded()
    assert.ok(
      await cards.last().evaluate((el) => {
        const r = el.getBoundingClientRect()
        return r.left >= 0 && r.right <= innerWidth + 1 && r.top >= 0 && r.bottom <= innerHeight + 1
      }),
    )
    await page.locator('.workflow-picker .workflow-search').scrollIntoViewIfNeeded()
    await cards.first().scrollIntoViewIfNeeded()
    if (width === 360) await page.screenshot({ path: 'local/menu-mobile.png' })
    await press('Escape')
    await settings.click()
    await checkBounds('.settings-page,.settings-panel,.settings-page .menu-tabs')
    // Short windows scroll inside the appearance panel. Check each row after
    // revealing it, including the last theme which used to start below the fold.
    for (const row of ['.designs', '.themes']) {
      await page.locator(row).scrollIntoViewIfNeeded()
      await checkBounds(row + ' button')
    }
    await tab('资源与服务').click()
    await checkBounds('.settings-page,.settings-panel')
    await press('Escape')
  }

  const other = await page.context().newPage()
  await other.goto(server.url)
  await other.locator('.connection i.lit').waitFor()
  await settings.click()
  await button('深色主题').click()
  await other.locator('html[data-theme="dark"]').waitFor()
  await style('简约').click()
  await other.locator('html[data-design="minimal"][data-theme="dark"]').waitFor()
  await page.evaluate(() => localStorage.setItem('lp.canvas.design', 'unsupported'))
  await other.locator('html[data-design="classic"][data-theme="dark"]').waitFor()
  await style('经典').click()
  await minimap.uncheck()
  await other.locator('.hud.mini').waitFor({ state: 'detached' })
  await other.addInitScript(() =>
    Object.defineProperty(window, 'localStorage', {
      get() {
        throw Error('Storage denied for test')
      },
      configurable: true,
    }),
  )
  await other.reload()
  await other.locator('.settings-trigger').click()
  await other.getByRole('button', { name: '深色主题' }).click()
  await other.locator('html[data-theme="dark"]').waitFor()
  await other.getByRole('button', { name: '简约', exact: true }).click()
  await other.locator('html[data-design="minimal"][data-theme="dark"]').waitFor()
  await other.getByText(/偏好仅在当前页面生效/).waitFor()
  await other.close()
  console.log(
    'PASS settings, keyboard, design, theme and grid persistence, multi-window, template search, mobile layout',
  )
})
