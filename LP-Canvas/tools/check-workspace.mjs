import { withPage } from './with-engine.mjs'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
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
  assert.equal(copied.nodes.length, 8)
  assert.notEqual(copied.nodes.at(-1).group, original.group)
  assert.deepEqual(copied.nodes[0], original)
  assert.equal(copied.edges.length, 6)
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
  await other.close()
  await page.locator('.flowname').click()
  await page.getByRole('tab', { name: '最近工作流' }).click()
  await page.locator('.workflow-list button').filter({ hasText: '另一窗口改动' }).click()
  await page.waitForTimeout(470)
  assert.equal((await read()).name, '另一窗口改动')
  const file = page.waitForEvent('download')
  await page.locator('.flowname').click()
  await page.locator('.save').click()
  const exported = JSON.parse(await readFile(await (await file).path(), 'utf8'))
  assert.ok(exported.engine && !JSON.stringify(exported).includes('drafts'))
  await page
    .locator('input[type=file]')
    .first()
    .setInputFiles({
      name: 'v2.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify({ ...exported, engine: '9.0.0' })),
    })
  await page.locator('.compat-message').filter({ hasText: '9.0.0' }).waitFor()
  console.log(
    'PASS native field search, group, Alt drag, undo, recover two windows, workflow engine warning',
  )
})
