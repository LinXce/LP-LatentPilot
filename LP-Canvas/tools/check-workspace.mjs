import { captureSave } from './save-picker.mjs'
import { withPage } from './with-engine.mjs'
import assert from 'node:assert/strict'
await withPage(async (page, server) => {
  const read = async () => page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  await page.locator('.library input').fill('gradient_accumulation')
  const kinds = () =>
    page.locator('.library .entry').evaluateAll((nodes) => nodes.map((n) => n.dataset.kind).sort())
  assert.deepEqual(await kinds(), ['batch', 'train'])
  await page.locator('.library input').fill('lora.rank')
  assert.deepEqual(await kinds(), ['adapter', 'layer_group', 'new_lora'])
  await page.locator('.library input').fill('lora.svd_drop_loud')
  assert.deepEqual(await kinds(), ['adapter', 'calibration', 'new_lora'])
  for (const term of [
    'Anima Base',
    'anima',
    'Krea 2',
    'krea2',
    'ＫＲＥＡ-２',
    'MOSS SFT',
    'moss_image_base',
  ]) {
    await page.locator('.library input').fill(term)
    assert.deepEqual(await kinds(), ['model'], term)
  }
  await page.locator('.library input').fill('')
  await page.locator('.stage').focus()
  await page.keyboard.press('Space')
  const quick = page.getByPlaceholder('搜索兼容节点')
  for (const term of ['anima', 'KREA 2']) {
    await quick.fill(term)
    assert.deepEqual(await page.locator('.port-menu .choice-name').allInnerTexts(), ['底模组件'], term)
  }
  await quick.press('Escape')
  const header = page.locator('[data-node=model] header strong')
  await header.click()
  await page.keyboard.down('Control')
  await page.locator('[data-node=adapter] header strong').click()
  await page.keyboard.up('Control')
  await page.keyboard.press('Control+g')
  const group = page.locator('[data-cluster]')
  await group.waitFor()
  await page.waitForTimeout(460)
  const next = await read()
  const original = next.nodes.find((n) => n.id === 'model')
  assert.ok(original.group)
  const box = await group.boundingBox()
  await page.keyboard.down('Alt')
  await page.mouse.move(box.x + 12, box.y + 7)
  await page.mouse.down()
  await page.mouse.move(box.x + 112, box.y + 177, { steps: 10 })
  await page.mouse.up()
  await page.keyboard.up('Alt')
  await page.waitForTimeout(500)
  const copied = await read()
  assert.equal(copied.nodes.length, next.nodes.length + 2)
  assert.notEqual(copied.nodes.at(-1).group, original.group)
  assert.deepEqual(copied.nodes[0], original)
  assert.equal(copied.edges.length, next.edges.length + 1)
  await page.keyboard.press('Control+z')
  assert.equal(await group.count(), 1)
  await page.keyboard.press('Control+z')
  assert.equal(await group.count(), 0)
  await page.waitForTimeout(475)
  const other = await page.context().newPage()
  await other.goto(server.url)
  await other.locator('.connection i.lit').waitFor()
  await other.waitForTimeout(460)
  const rename = async (p, text) => {
    await p.locator('.flowname').click()
    const name = p.getByLabel('工作流名称')
    await name.fill(text)
    await name.press('Tab')
    await name.press('Escape')
    await p.waitForTimeout(480)
  }
  await rename(page, '主窗口草稿')
  await rename(other, '另一窗口改动')
  assert.equal((await read()).name, '主窗口草稿')
  const writes = []
  other.on('request', (r) => {
    if (r.method() === 'POST' && r.url().endsWith('/workflow-drafts')) writes.push(r.postDataJSON().key)
  })
  await other.locator('.flowname').click()
  await other.getByText('空白工作流', { exact: true }).click()
  await rename(other, '另一窗口第二页')
  const tab = (name) => other.locator('.workflow-pages').getByRole('tab', { name, exact: true })
  await tab('另一窗口改动').click()
  await rename(other, '另一窗口改动最新版')
  await tab('另一窗口第二页').click()
  await other.close()
  assert.deepEqual(writes, [], 'a recovery window must not replace the primary draft files')
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  assert.equal((await read()).name, '主窗口草稿')
  await page.locator('.flowname').click()
  await page.getByRole('tab', { name: '最近草稿' }).click()
  await page.locator('.workflow-list button').filter({ hasText: '另一窗口第二页' }).waitFor()
  await page.locator('.workflow-list button').filter({ hasText: '另一窗口改动最新版' }).click()
  await page.waitForTimeout(470)
  assert.equal((await read()).name, '另一窗口改动最新版')
  console.log('PASS recovery after two-window edits preserves inactive tabs and leaves shared files alone')
  const readSaved = await captureSave(page)
  await page.locator('.flowname').click()
  await page.locator('.export-workflow').click()
  const exported = JSON.parse((await readSaved()).content)
  assert.ok(exported.engine && !JSON.stringify(exported).includes('drafts'))
  const workspace = page.locator('.workspace')
  const beforeWarning = await workspace.boundingBox()
  await page
    .locator('input[type=file]')
    .first()
    .setInputFiles({
      name: 'v2.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify({ ...exported, engine: '9.0.0' })),
    })
  const bar = page.locator('.bar')
  const warning = bar.locator('.compat-message')
  const trigger = bar.locator('.status-trigger')
  const details = bar.locator('.message-details')
  await warning.waitFor()
  const impact = warning.getByText('参数默认值可能不同', { exact: true })
  const action = warning.getByText('，请先预检', { exact: true })
  const [first, second] = await Promise.all([impact.boundingBox(), action.boundingBox()])
  assert.ok(first && second && first.y === second.y && first.x + first.width <= second.x)
  assert.match(await trigger.getAttribute('aria-label'), /来源引擎 9\.0\.0/)
  assert.deepEqual(
    await workspace.boundingBox(),
    beforeWarning,
    'a version warning must not move the canvas',
  )
  await trigger.press('Enter')
  await details.waitFor()
  const explanation = await details.innerText()
  assert.match(explanation, /来源引擎 9\.0\.0 · 当前引擎/)
  assert.match(explanation, /未指定的参数.*当前引擎的默认值/)
  assert.match(explanation, /「预检」.*「生效参数」.*「引擎默认」/)
  await page.keyboard.press('Escape')
  await details.waitFor({ state: 'detached' })

  // A long queue, persistent warning and transient notice must share a single row.
  await page.route('**/api/v1/monitor?**', (route) =>
    route.fulfill({ json: { active: 103, queued: 103, paused: true, recent: [] } }),
  )
  const queue = bar.locator('.panel-toggle')
  await queue.click()
  await page.locator('.run-panel').waitFor()
  await queue.click()
  await bar.locator('.queue-cue').filter({ hasText: '等待恢复出队' }).waitFor()
  await page.setViewportSize({ width: 320, height: 580 })
  await page
    .locator('input[type=file]')
    .first()
    .setInputFiles({
      name: 'bad.json',
      mimeType: 'application/json',
      buffer: Buffer.from('{bad-json'),
    })
  await bar.locator('.toast').filter({ hasText: '无法解析' }).waitFor()
  assert.equal(await queue.getAttribute('aria-label'), '队列暂停 · 103')
  assert.ok(await bar.evaluate((el) => el.scrollWidth <= el.clientWidth + 1 && el.offsetHeight <= 36))
  await trigger.click()
  await details.waitFor()
  assert.match(await details.innerText(), /来源引擎 9\.0\.0/)
  assert.match(await details.innerText(), /无法解析/)
  const bounds = await details.boundingBox()
  assert.ok(bounds.x >= 0 && bounds.x + bounds.width <= 320 && bounds.y + bounds.height <= 545)
  await bar.getByRole('button', { name: '关闭消息', exact: true }).click()
  await details.waitFor({ state: 'detached' })
  assert.equal(await bar.locator('.toast').count(), 0)
  assert.ok(await warning.isVisible())
  console.log(
    'PASS native field search, group, Alt drag, undo, recover two windows, status bar warnings and messages',
  )
})
