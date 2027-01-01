import { captureSave } from './save-picker.mjs'
import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
import { http } from './flows.mjs'

await withPage(async (page, server) => {
  const { api } = await http(server)
  let downloads = 0
  page.on('download', () => downloads++)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const key = (k) => page.keyboard.press(k)
  const tabs = page.locator('.workflow-pages')
  const tab = (name) => tabs.getByRole('tab', { name, exact: true })
  const active = tabs.locator('.page-tab[aria-selected=true]')
  const form = page.locator('dialog.entry-form')
  const steps = page.locator('[id="in-training.max_steps"]')
  const closing = page.locator('dialog.close-page-dialog')
  const dirty = (name) => tab(name).locator('.dirty').count()
  const close = (name) => button('关闭页签 ' + name).click()
  const rows = async () => (await api('/library?kind=workflow')).items
  const read = (row) => api('/library/' + row.id)
  const step = (row) => row.payload.nodes.find((item) => item.id === 'train').params['training.max_steps']
  const saveForm = async (name) => {
    await form.getByLabel('名称', { exact: true }).fill(name)
    await button('保存', form).click()
    await form.waitFor({ state: 'detached' })
  }
  const open = async (name) => {
    await key('Control+o')
    const picker = page.locator('dialog.new-workflow')
    await picker.locator('.shelf-list').getByText(name, { exact: true }).dblclick()
    await picker.waitFor({ state: 'detached' })
  }
  const rename = async (label) => {
    await active.dblclick()
    const input = tabs.getByLabel('重命名工作流')
    await input.fill(label)
    await input.press('Enter')
    await tab(label).waitFor()
  }
  const save = async () => {
    const response = page.waitForResponse('**/api/v1/library/save')
    await key('Control+s')
    const res = await response
    assert.equal(res.status(), 200)
    await active.locator('.dirty').waitFor({ state: 'detached' })
    return res.json()
  }
  const change = async (n) => {
    await steps.fill(String(n))
    await steps.press('Tab')
  }
  const snap = async (name) => {
    if ((await page.locator('.toast').isVisible()) && !(await page.locator('dialog[open]').count()))
      await button('关闭消息').click()
    await page.screenshot({ path: 'local/pages-' + name + '.png' })
  }

  const first = 'MOSS 角色训练'
  const second = 'Anima 角色训练'
  const third = 'MOSS 风格对照'
  await steps.fill('37')
  await key('Control+s')
  await form.waitFor()
  await key('Escape')
  assert.equal((await rows()).length, 0)
  assert.equal(await steps.inputValue(), '37')
  await key('Control+s')
  await saveForm(first)
  const original = (await rows())[0]
  assert.equal(step(await read(original)), 37)
  assert.equal(await active.innerText(), first)
  assert.equal(await dirty(first), 0)
  await button('放大').click()
  assert.equal(await dirty(first), 0)
  const zoom = await page.locator('[title="恢复 100%"]').innerText()
  await steps.fill('41')
  const newer = await save()
  assert.equal(newer.id, original.id)
  assert.equal(newer.revision, 2)
  assert.equal(step(await read(original)), 41)
  assert.equal((await rows()).length, 1)
  assert.equal(downloads, 0)
  console.log('PASS Ctrl+S from focused fields, cancel, create, revise, no downloads or duplicate rows')

  await change(58)
  const row2 = await api('/library/save', {
    name: second,
    kind: 'workflow',
    payload: { ...(await read(original)).payload, name: second },
  })
  await open(second)
  assert.equal(await active.innerText(), second)
  assert.equal(await steps.inputValue(), '41')
  await change(64)
  await open(first)
  assert.equal(await steps.inputValue(), '58')
  assert.equal(await tabs.getByRole('tab').count(), 2)
  assert.equal(await page.locator('[title="恢复 100%"]').innerText(), zoom)
  await key('Control+z')
  assert.equal(await steps.inputValue(), '41')
  assert.equal(await dirty(first), 0)
  assert.equal(await dirty(second), 1)
  await key('Control+y')
  assert.equal(await steps.inputValue(), '58')
  await tab(second).click()
  await key('Control+z')
  assert.equal(await steps.inputValue(), '41')
  assert.equal(await dirty(second), 0)
  await key('Control+y')
  assert.equal(await steps.inputValue(), '64')
  await tab(second).focus()
  await key('ArrowLeft')
  assert.equal(await active.innerText(), first)
  await close(second)
  const dismiss = button('关闭对话框', closing)
  await dismiss.waitFor()
  assert.deepEqual(await closing.locator('footer button').allInnerTexts(), ['不保存', '保存并关闭'])
  assert.ok(await dismiss.evaluate((el) => el === document.activeElement))
  assert.ok(
    await button('不保存', closing).evaluate((el) => {
      const style = getComputedStyle(el)
      const box = el.getBoundingClientRect()
      const save = el.nextElementSibling.getBoundingClientRect()
      return (
        style.borderColor === style.color &&
        style.borderStyle === 'solid' &&
        parseFloat(style.borderWidth) > 0 &&
        box.right < save.left &&
        save.left - box.right < 16
      )
    }),
  )
  await dismiss.click()
  await closing.waitFor({ state: 'detached' })
  assert.equal(await dirty(second), 1)
  await close(second)
  await key('Escape')
  await closing.waitFor({ state: 'detached' })
  assert.equal(await dirty(second), 1)
  assert.equal(step(await read(row2)), 41)
  assert.equal(await active.innerText(), first)
  await close(second)
  await button('保存并关闭', closing).click()
  await tab(second).waitFor({ state: 'detached' })
  assert.equal(step(await read(row2)), 64)
  assert.equal(step(await read(original)), 41)
  assert.equal(await steps.inputValue(), '58')
  await key('Control+Shift+s')
  await saveForm(third)
  const copy = (await rows()).find((r) => r.name === third)
  assert.notEqual((await read(copy)).payload.id, (await read(original)).payload.id)
  assert.equal(step(await read(copy)), 58)
  assert.equal(downloads, 0)
  await open(second)
  await change(66)
  await open(first)
  assert.equal(await steps.inputValue(), '41')
  await button('适应视图 (F)').click()
  await snap('light')
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  assert.equal(await tabs.getByRole('tab').count(), 3)
  assert.equal(await active.innerText(), first)
  assert.equal(await dirty(second), 1)
  await tab(second).click()
  assert.equal(await steps.inputValue(), '66')
  assert.equal((await save()).id, row2.id)
  assert.equal(step(await read(row2)), 66)
  console.log(
    'PASS same graph id, page-local undo/redo, selection, zoom, background close, copy and reload',
  )

  const savedFirst = await read(original)
  await tab(first).click()
  await change(87)
  const altered = await api('/library/save', {
    id: original.id,
    revision: savedFirst.revision,
    kind: 'workflow',
    name: '外部修改',
    payload: savedFirst.payload,
  })
  await key('Control+s')
  await form.getByText(/未被覆盖/).waitFor()
  assert.equal(await dirty(first), 1)
  assert.equal((await read(altered)).name, '外部修改')
  await snap('conflict')
  await key('Escape')
  await form.waitFor({ state: 'detached' })
  await close(first)
  await button('不保存', closing).click()
  await open('外部修改')
  assert.equal(await steps.inputValue(), '41')
  assert.equal(await active.innerText(), '外部修改')
  console.log('PASS concurrent library edit remains intact, discard and reopen exact saved state')

  let release
  const delayed = new Promise((resolve) => {
    release = resolve
  })
  const path = '**/api/v1/library/save'
  await page.route(path, async (route) => {
    const response = await route.fetch()
    await delayed
    await route.fulfill({ response })
  })
  await change(102)
  const sent = page.waitForRequest(path)
  await key('Control+s')
  await sent
  await change(144)
  await tab(third).click()
  release()
  await tabs.locator('.saving').waitFor({ state: 'detached' })
  await page.unroute(path)
  assert.equal(await active.innerText(), third)
  assert.equal(await steps.inputValue(), '58')
  assert.equal(step(await read(altered)), 102)
  assert.equal(await dirty('外部修改'), 1)
  await tab('外部修改').click()
  assert.equal(await steps.inputValue(), '144')
  await save()
  assert.equal(step(await read(altered)), 144)
  await rename('MOSS 延迟保存')
  await save()
  assert.equal((await read(altered)).name, 'MOSS 延迟保存')
  assert.equal(downloads, 0)
  console.log(
    'PASS late save response targets its original tab, retains new edits and original entry on rename',
  )

  await button('展开训练面板').click()
  const panel = page.locator('.training-panel')
  await panel.getByLabel('搜索训练参数').fill('training.batch_size')
  const batch = panel.locator('[data-parameter="training.batch_size"] input')
  await batch.fill('3')
  await save()
  assert.equal(
    (await read(altered)).payload.nodes.find((n) => n.kind === 'train').params['training.batch_size'],
    3,
  )
  await tab(second).click()
  await panel.getByLabel('搜索训练参数').fill('training.batch_size')
  assert.notEqual(await batch.inputValue(), '3')
  await tab('MOSS 延迟保存').click()
  await button('返回画布', panel).first().click()
  assert.equal(await steps.inputValue(), '144')
  await button('新建工作流页签').click()
  const picker = page.locator('dialog.new-workflow')
  await button('空白画布', picker).click()
  await button('创建空白画布', picker).click()
  await rename('未完成的画布')
  await close('未完成的画布')
  await button('保存并关闭', closing).click()
  await form.waitFor()
  await key('Escape')
  await tab('未完成的画布').waitFor()
  await close('未完成的画布')
  await button('保存并关闭', closing).click()
  await saveForm('新建空白')
  await tab('新建空白').waitFor({ state: 'detached' })
  assert.ok((await rows()).some((r) => r.name === '新建空白'))
  await button('设置').click()
  await button('深色主题').click()
  await key('Escape')
  await page.locator('html[data-theme=dark]').waitFor()
  await button('适应视图 (F)').click()
  await snap('dark')
  for (const [width, height] of [
    [1366, 768],
    [975, 630],
    [760, 600],
    [360, 640],
    [320, 568],
  ]) {
    await page.setViewportSize({ width, height })
    await active.focus()
    await key('Home')
    await key('End')
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))))
    assert.ok(
      await active.evaluate((n) => {
        const r = n.getBoundingClientRect()
        const list = n.closest('[role=tablist]').getBoundingClientRect()
        return (
          r.width > 60 &&
          r.left >= list.left - 2 &&
          r.right <= list.right + 2 &&
          r.top > 0 &&
          r.bottom < innerHeight
        )
      }),
      'Active tab clipped at width ' + width,
    )
    if (width === 360) await snap('narrow')
  }
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.locator('.flowname').click()
  const readSaved = await captureSave(page)
  await button('导出工作流').click()
  const downloaded = await readSaved()
  assert.equal(JSON.parse(downloaded.content).name, 'MOSS 延迟保存')
  assert.equal(downloads, 0)
  await page.locator('button[title="打开参数"]').click()
  await change(201)
  const library = page.locator('.resource-window')
  await button('工作流管理').click()
  await library.locator('.shelf-list').getByText('MOSS 延迟保存', { exact: true }).click()
  await button('重命名', library).click()
  await saveForm('管理页已改名')
  await library.getByRole('heading', { name: '管理页已改名', exact: true }).waitFor()
  await key('Escape')
  await tab('管理页已改名').waitFor()
  assert.equal(await dirty('管理页已改名'), 1)
  assert.equal(step(await read(altered)), 144)
  assert.equal((await save()).id, altered.id)
  assert.equal(step(await read(altered)), 201)
  await button('工作流管理').click()
  await library.locator('.shelf-list').getByText('管理页已改名', { exact: true }).click()
  await button('移除', library).click()
  await button('确认移除').click()
  await library.getByText('条目已移除', { exact: true }).waitFor()
  await key('Escape')
  assert.equal(await dirty('管理页已改名'), 1)
  await key('Control+s')
  await saveForm('重新保存')
  assert.notEqual((await rows()).find((r) => r.name === '重新保存').id, altered.id)

  // Fail only the second write of a paired draft + tab update.
  const pair = () =>
    page.evaluate(() => [
      localStorage.getItem('lp.canvas.workflow.v1'),
      localStorage.getItem('lp.canvas.pages.v1.lp.canvas.workflow.v1'),
    ])
  const before = await pair()
  await page.evaluate(() => {
    const prior = Storage.prototype.setItem
    Storage.prototype.setItem = function (k, v) {
      if (k.startsWith('lp.canvas.pages.')) throw new DOMException('test quota', 'QuotaExceededError')
      return prior.call(this, k, v)
    }
    window.restoreStorage = () => {
      Storage.prototype.setItem = prior
    }
  })
  await change(203)
  await page.getByText(/未能完整缓存/).waitFor()
  assert.deepEqual(await pair(), before)
  await page.evaluate(() => window.restoreStorage())
  await save()
  assert.equal(step(await read((await rows()).find((r) => r.name === '重新保存'))), 203)
  console.log(
    'PASS focused training panel save, library rename and deletion, partial write rollback and retry',
  )
  for (const name of ['重新保存', second, third]) await close(name)
  assert.equal(await tabs.getByRole('tab').count(), 1)
  await page.locator('.blank-graph').waitFor()
  console.log(
    'PASS close unsaved pages safely, light/dark, compact screens, explicit export and last-tab close',
  )
  await page.setViewportSize({ width: 1920, height: 960 })
  for (let i = 1; i <= 5; i++) {
    if (i > 1) {
      await button('新建工作流页签').click()
      await button('空白画布', picker).click()
      await button('创建空白画布', picker).click()
      await picker.waitFor({ state: 'detached' })
    }
    await rename('MOSS-Image ' + (i % 2 ? 'Base' : 'SFT') + ' · 训练工作流 · 特别长的页签标题 ' + i)
    assert.equal(await tabs.getByRole('tab').count(), i)
    const gap = await tabs.evaluate(
      (root) =>
        root.querySelector('.new-page').getBoundingClientRect().left -
        root.querySelector('.workflow-page:last-child').getBoundingClientRect().right,
    )
    assert.ok(Math.abs(gap - 3) < 1, 'Unexpected gap after ' + i + ' tabs: ' + gap)
    if (i === 4) {
      await page.setViewportSize({ width: 820, height: 740 })
      await tabs.locator('.page-scroll').first().waitFor()
      await active.press('Home')
      await page.waitForFunction(() => document.querySelector('.page-list').scrollLeft === 0)
      const movement = await tabs.locator('.page-list').evaluate((list) => {
        const wheel = (init) => list.dispatchEvent(new WheelEvent('wheel', { ...init, cancelable: true }))
        wheel({ deltaX: 45, deltaY: -1 })
        const horizontal = list.scrollLeft
        wheel({ deltaMode: 1, deltaY: 2 })
        const lines = list.scrollLeft
        wheel({ deltaY: -30, ctrlKey: true })
        return [horizontal, lines, list.scrollLeft]
      })
      assert.deepEqual(movement, [45, 77, 77])
      await active.press('End')
      await page.setViewportSize({ width: 960, height: 740 })
      await tabs.locator('.page-scroll').first().waitFor({ state: 'detached' })
      assert.equal(await tabs.locator('.page-list').evaluate((el) => el.scrollLeft), 0)
      await page.setViewportSize({ width: 1920, height: 960 })
      console.log('PASS horizontal trackpad movement and overflow arrows release their own width')
    }
  }
  for (const width of [1140, 960, 420, 320]) {
    await page.setViewportSize({ width, height: 740 })
    await active.focus()
    await key('Home')
    await key('End')
    await page.waitForFunction(() => {
      const list = document.querySelector('.page-list').getBoundingClientRect()
      const tab = document.querySelector('.workflow-page.current').getBoundingClientRect()
      const plus = document.querySelector('.new-page').getBoundingClientRect()
      return (
        plus.left >= list.right &&
        plus.right <= window.innerWidth &&
        tab.left >= list.left - 1 &&
        tab.right <= list.right + 1
      )
    })
  }
  await button('新建工作流页签').click()
  await picker.waitFor()
  await key('Escape')
  console.log(
    'PASS clipped workflow names leave a constant gap before the plus, which stays reachable on overflow',
  )
})

await withPage(async (page, service) => {
  const { api } = await http(service)
  const steps = page.locator('[id="in-training.max_steps"]')
  const active = page.locator('.page-tab[aria-selected=true]')
  const closing = page.locator('dialog.close-page-dialog')
  const key = (k) => page.keyboard.press(k)
  await steps.fill('41')
  await key('Control+s')
  const form = page.locator('dialog.entry-form')
  await form.getByLabel('名称', { exact: true }).fill('重载测试')
  await form.getByRole('button', { name: '保存', exact: true }).click()
  await form.waitFor({ state: 'detached' })
  const [record] = (await api('/library?kind=workflow')).items
  await steps.fill('53')
  await page.getByText('正在编辑…', { exact: true }).waitFor()
  assert.equal(await active.locator('.dirty').count(), 1)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  assert.equal(await steps.inputValue(), '53')
  const stored = await api('/library/' + record.id)
  assert.equal(stored.payload.nodes.find((n) => n.kind === 'train').params['training.max_steps'], 41)
  assert.equal(stored.payload.nodes.find((n) => n.kind === 'sample').params['sample.enabled'], false)
  assert.ok(stored.payload.nodes.find((n) => n.kind === 'prompts').params['sample.negative_prompt'])
  assert.equal(await active.locator('.dirty').count(), 1)
  await steps.fill('55')
  await steps.press('Escape')
  assert.equal(await steps.inputValue(), '53')
  await steps.fill('-1')
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  assert.equal(await steps.inputValue(), '53')
  await active.dblclick()
  const rename = page.getByLabel('重命名工作流')
  await rename.fill('未确认的名称')
  await rename.press('Backspace')
  assert.equal(await rename.inputValue(), '未确认的名')
  await rename.press('Escape')
  await page.getByText('正在编辑…', { exact: true }).waitFor({ state: 'detached' })
  await page.locator('.stage button[title="自动排布"]').focus()
  await key('Backspace')
  assert.equal(await page.locator('.stage .block.train').count(), 1)
  await active.click()
  await key('Backspace')
  assert.equal(await page.locator('.stage .block.train').count(), 1)
  assert.equal(await page.locator('.stage .wires g').count(), stored.payload.edges.length)
  await key('Delete')
  await closing.waitFor()
  await key('Escape')
  await closing.waitFor({ state: 'detached' })
  console.log(
    'PASS refresh preserves a pending numeric edit only in the draft, tab keys leave the graph alone',
  )
})
