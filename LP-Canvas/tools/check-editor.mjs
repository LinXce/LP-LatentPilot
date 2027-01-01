import { captureSave } from './save-picker.mjs'
import { withPage } from './with-engine.mjs'
import assert from 'node:assert/strict'
await withPage(async (page, api) => {
  const count = () => page.locator('[data-node]').count()
  await page.waitForTimeout(260)
  await page.screenshot({ path: 'local/editor.png' })
  assert.equal(await count(), 8)
  await page.keyboard.press('Space')
  const search = page.getByPlaceholder('搜索兼容节点')
  await search.fill('LORA.RANK')
  assert.deepEqual(
    (await page.locator('.port-menu .choice-name').allInnerTexts()).map((t) => t.trim()).sort(),
    ['新建 LoRA', '分层训练策略', '微调算法'].sort(),
  )
  await search.press('Escape')
  await search.waitFor({ state: 'hidden' })
  const title = await page.locator('.bar').innerText()
  console.log(api.url, title)
  await page.locator('[data-node=adapter] header strong').click()
  await page.locator('[id="in-components.adapter"]').selectOption('lokr')
  await page.locator('[id="in-lokr.rank"]').fill('0')
  await page.keyboard.press('Tab')
  await page.locator('[id="in-components.adapter"]').selectOption('lora')
  assert.equal(await page.locator('[id="in-lora.rank"]').inputValue(), '16')
  await page.locator('[id="in-components.adapter"]').selectOption('lokr')
  assert.equal(await page.locator('[id="in-lokr.rank"]').inputValue(), '0')
  await page.locator('[data-kind=optimizer] .choice-add').click()
  assert.equal(await count(), 9)
  await page.keyboard.press('Control+z')
  assert.equal(await count(), 8)
  const readSaved = await captureSave(page)
  await page.locator('.flowname').click()
  await page.locator('.export-workflow').click()
  const savedFile = await readSaved()
  const file = {
    name: savedFile.name,
    mimeType: 'application/json',
    buffer: Buffer.from(savedFile.content),
  }
  await page.locator('input[type=file]').first().setInputFiles(file)
  await page.waitForTimeout(460)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await page.locator('[data-node=adapter] header strong').click()
  assert.equal(await page.locator('[id="in-lokr.rank"]').inputValue(), '0')
  await page.setViewportSize({ width: 980, height: 735 })
  await page.keyboard.press('f')
  await page.waitForTimeout(200)
  await page.screenshot({ path: 'local/narrow.png' })
  assert.ok(
    await page.evaluate(() => {
      const r = document.querySelector('.stage').getBoundingClientRect()
      return [...document.querySelectorAll('.block')].every((el) => {
        const b = el.getBoundingClientRect()
        return b.left >= r.left && b.right <= r.right && b.top >= r.top && b.bottom <= r.bottom
      })
    }),
  )
  console.log('PASS editor shell, schema, draft, save and reload')
})
