import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { withPage } from './with-engine.mjs'
import { http } from './flows.mjs'

await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const tab = (name, root = page) => root.getByRole('tab', { name, exact: true })
  const name = page.locator('.page-tab[aria-selected=true]')
  const trigger = page.locator('.flowname')
  const menu = page.locator('.file-menu')
  const dialog = page.locator('dialog.new-workflow')
  const local = dialog.locator('.local-workflows')
  const preview = local.locator('.local-preview h3')
  const list = local.locator('.shelf-list')
  const open = button('打开工作流', dialog)
  const search = local.getByLabel('搜索工作流', { exact: true })
  const key = (value) => page.keyboard.press(value)
  const screenshot = (tag) => page.screenshot({ path: 'local/picker-' + tag + '.png' })
  const bounds = async (root, selectors) => {
    const issues = await root
      .locator(selectors)
      .evaluateAll((els) =>
        els
          .filter(
            (e) =>
              e.scrollWidth > e.clientWidth + 2 &&
              !['auto', 'scroll'].includes(getComputedStyle(e).overflowX),
          )
          .map((e) => [e.className, e.clientWidth, e.scrollWidth]),
      )
    assert.deepEqual(issues, [], String(page.viewportSize().width))
  }
  const original = '从画布保存'
  const download = page.waitForEvent('download')
  await trigger.click()
  await page.locator('.export-workflow').click()
  const base = JSON.parse(await readFile(await (await download).path(), 'utf8'))
  const save = (title, id, revision) =>
    api('/library/save', {
      kind: 'workflow',
      name: title,
      payload: { ...base, name: title },
      id,
      revision,
    })
  let chooserCount = 0
  page.on('filechooser', () => chooserCount++)
  await trigger.click()
  await button('打开工作流', menu).click()
  await local.getByText('还没有保存的工作流').first().waitFor()
  assert.equal(await tab('本地工作流', dialog).getAttribute('aria-selected'), 'true')
  assert.equal(chooserCount, 0)
  assert.ok(await open.isDisabled())
  await screenshot('empty')
  await button('保存当前画布', dialog).click()
  const entry = page.locator('dialog.entry-form')
  await entry.getByLabel('名称', { exact: true }).fill('从画布保存')
  await button('保存', entry).click()
  await preview.getByText('从画布保存').waitFor()
  assert.equal(await name.innerText(), original)
  assert.equal((await api('/library?kind=workflow')).total, 1)
  await key('Escape')
  await dialog.waitFor({ state: 'detached' })
  const target = await save('青山 02')
  await save('LoKr 角色精调')
  await save('MOSS 风格训练')
  await button('打开本地工作流').click()
  await preview.getByText('MOSS 风格训练').waitFor()
  await list.getByText('LoKr 角色精调').click()
  await preview.getByText('LoKr 角色精调').waitFor()
  assert.equal(await name.innerText(), original)
  await screenshot('saved')
  await key('Control+f')
  assert.ok(await search.evaluate((n) => n === document.activeElement))
  await search.fill('qs 02')
  await preview.getByText('青山 02').waitFor()
  assert.equal(await list.locator('button').count(), 1)
  await save('青山 03', target.id, target.revision)
  await open.click()
  await local
    .getByRole('alert')
    .getByText(/已更改/)
    .waitFor()
  assert.equal(await name.innerText(), original)
  await search.fill('')
  await preview.getByText('青山 03').waitFor()
  await open.click()
  await dialog.waitFor({ state: 'detached' })
  assert.equal(await name.innerText(), '青山 03')
  await key('Control+z')
  assert.equal(await name.innerText(), '青山 03')
  await tab(original).click()
  assert.equal(await name.innerText(), original)
  assert.equal(chooserCount, 0)
  console.log(
    'PASS open goes to saved workflows, search, preview, stale revision, page isolation and no file dialog',
  )

  await key('Control+o')
  await preview.waitFor()
  assert.ok(await search.evaluate((n) => n === document.activeElement))
  await key('ArrowDown')
  assert.ok(
    await list
      .locator('button')
      .first()
      .evaluate((n) => n === document.activeElement),
  )
  await key('ArrowUp')
  assert.ok(await search.evaluate((n) => n === document.activeElement))
  await list.getByText('MOSS 风格训练').dblclick()
  await dialog.waitFor({ state: 'detached' })
  assert.equal(await name.innerText(), 'MOSS 风格训练')
  await button('新建工作流').click()
  assert.equal(await tab('工作流模板', dialog).getAttribute('aria-selected'), 'true')
  await dialog.getByLabel('新工作流名称').fill('模板草稿')
  await tab('本地工作流', dialog).click()
  await button('最近草稿', dialog).click()
  await local.locator('.draft-list').getByText(original, { exact: true }).waitFor()
  await screenshot('recent')
  await tab('工作流模板', dialog).click()
  assert.equal(await dialog.getByLabel('新工作流名称').inputValue(), '模板草稿')
  await tab('本地工作流', dialog).click()
  await button('最近草稿', dialog).click()
  await local.locator('.draft-list').getByText(original, { exact: true }).dblclick()
  await dialog.waitFor({ state: 'detached' })
  assert.equal(await name.innerText(), original)
  console.log('PASS sidebar, Ctrl+O, double click, template name preserved and recent draft reopen')

  let reads = 0
  page.on('request', (r) => {
    if (new URL(r.url()).pathname.match(/\/library\/[0-9a-f]{32}$/)) reads++
  })
  await trigger.click()
  await tab('本地工作流', menu).click()
  await menu.getByText('青山 03').waitFor()
  await screenshot('quick')
  assert.equal(reads, 0)
  await menu.getByText('青山 03').click()
  await menu.waitFor({ state: 'detached' })
  assert.equal(reads, 1)
  assert.equal(await name.innerText(), '青山 03')
  await trigger.click()
  const picker = page.waitForEvent('filechooser')
  await button('导入工作流', menu).click()
  const file = (title, body = { ...base, name: title }) => ({
    name: title + '.lpflow.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(body)),
  })
  await (await picker).setFiles(file('文件导入'))
  await name.getByText('文件导入').waitFor()
  assert.equal(chooserCount, 1)
  await key('Control+o')
  await tab('导入工作流', dialog).click()
  const upload = dialog.locator('input[type=file]')
  await upload.setInputFiles({ name: 'bad.json', mimeType: 'application/json', buffer: Buffer.from('{') })
  await dialog.getByText(/无法解析工作流 JSON/).waitFor()
  await upload.setInputFiles(file('损坏', { format: 99 }))
  await dialog.getByText(/工作流格式不兼容/).waitFor()
  assert.equal(await name.innerText(), '文件导入')
  await screenshot('import')
  const drag = await page.evaluateHandle(
    (payload) => {
      const transfer = new DataTransfer()
      transfer.items.add(new File([JSON.stringify(payload)], '工作流.json', { type: 'application/json' }))
      return transfer
    },
    { ...base, name: '拖入文件' },
  )
  await dialog.locator('.file-drop').dispatchEvent('drop', { dataTransfer: drag })
  await drag.dispose()
  await name.getByText('拖入文件').waitFor()
  assert.equal((await api('/library?kind=workflow')).total, 4)
  console.log(
    'PASS quick picker reads one detail, explicit file import, invalid file preservation, drag and drop',
  )
  for (const width of [320, 360, 601, 700, 900, 1440]) {
    await page.setViewportSize({ width, height: width < 750 ? 640 : 900 })
    await key('Control+o')
    await preview.waitFor()
    await bounds(
      dialog,
      '.menu-tabs,.local-index,.modal-content,.shelf-filter,.shelf-order,.local-preview,footer',
    )
    if (width === 360) await screenshot('narrow')
    await tab('导入工作流', dialog).click()
    await bounds(dialog, '.menu-tabs,.import-workflow,.file-drop,.modal-content,footer')
    await key('Escape')
    await dialog.waitFor({ state: 'detached' })
    await trigger.click()
    await tab('本地工作流', menu).click()
    await menu.getByText('青山 03').waitFor()
    await bounds(menu, '.menu-tabs,.workflow-picker,.local-index,.shelf-filter,.shelf-order')
    if (width === 360) await screenshot('quick-narrow')
    await key('Escape')
    await menu.waitFor({ state: 'detached' })
  }
  console.log('PASS local and import at six viewport sizes')
  // More than one page. Ctrl+O should always start a fresh search.
  for (let i = 0; i < 48; i++) await save('作品 ' + i)
  await key('Control+o')
  await preview.waitFor()
  await button('下一页', local).click()
  await local
    .locator('.shelf-pager')
    .getByText(/51.*52/)
    .waitFor()
  await preview.waitFor()
  assert.equal(await list.locator('button').count(), 2)
  await search.fill('青山 03')
  await preview.getByText('青山 03').waitFor()
  await search.press('Enter')
  await dialog.waitFor({ state: 'detached' })
  assert.equal(await name.innerText(), '青山 03')
  console.log('PASS pagination, all-page search and Enter on the selected workflow')

  await button('设置').click()
  await button('深色主题').click()
  await key('Escape')
  await page.locator('html[data-theme="dark"]').waitFor()
  await key('Control+o')
  await preview.waitFor()
  assert.notEqual(await preview.innerText(), '青山 03')
  await screenshot('dark')
  // Closing the chooser must invalidate an outstanding version check.
  const workflow = '**/api/v1/library/' + (await api('/library?kind=workflow')).items[0].id
  let unblock
  const gate = new Promise((resolve) => {
    unblock = resolve
  })
  await page.route(workflow, async (route) => {
    await gate
    await route.continue()
  })
  const started = page.waitForRequest(workflow)
  const done = page.waitForResponse(workflow)
  await open.click()
  await started
  await button('取消', dialog).click()
  await dialog.waitFor({ state: 'detached' })
  unblock()
  await (await done).finished()
  await page.unroute(workflow)
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))))
  assert.equal(await name.innerText(), '青山 03')
  await trigger.click()
  await tab('本地工作流', menu).click()
  await menu.locator('.shelf-list button').first().waitFor()
  await menu.locator('.shelf-list button').last().scrollIntoViewIfNeeded()
  await screenshot('quick-dark')
  await button('下一页', menu).click()
  await menu
    .locator('.shelf-pager')
    .getByText(/51.*52/)
    .waitFor()
  assert.equal(await menu.locator('.shelf-list button').count(), 2)
  await key('Escape')
  console.log('PASS late response after cancellation and dark quick picker with large library')
})
