import { captureSave } from './save-picker.mjs'
import { browser } from './chrome.mjs'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'
import assert from 'node:assert/strict'
const chrome = await browser()
try {
  const page = await chrome.newPage({ viewport: { width: 1380, height: 840 }, acceptDownloads: true })
  const errors = [],
    requests = []
  page.setDefaultTimeout(4500)
  page.on('pageerror', (e) => errors.push(e))
  page.on('request', (r) => {
    if (r.url().startsWith('http')) requests.push(r.url())
  })
  page.on('console', (m) => {
    if (m.type() === 'error') console.log(m.text().slice(0, 180))
  })
  await page.goto(
    pathToFileURL(resolve(process.argv[2] || process.env.LP_CANVAS_DIST || 'dist', 'index.html')).href,
  )
  await page.getByText('离线编辑', { exact: true }).waitFor()
  await page.locator('.page-tab[aria-selected=true]').click({ button: 'right' })
  const tabMenu = page.getByRole('menu', { name: /工作流操作/ })
  assert.ok(await tabMenu.getByRole('menuitem', { name: '重命名' }).isEnabled())
  assert.ok(await tabMenu.getByRole('menuitem', { name: '另存为' }).isDisabled())
  assert.ok(await tabMenu.getByRole('menuitem', { name: '打开本地文件夹' }).isDisabled())
  await page.keyboard.press('Escape')
  await tabMenu.waitFor({ state: 'detached' })
  assert.equal(await page.locator('.block').count(), 6)
  assert.equal(await page.locator('.topbar .primary').isDisabled(), true)
  assert.ok(await page.evaluate(() => document.querySelector('.brand img').naturalWidth > 0))
  const illustration = page.locator('.inspector-empty img')
  assert.equal(await illustration.count(), 0)
  await page.locator('.stage').click({ position: { x: 18, y: 20 } })
  await illustration.waitFor()
  await illustration.evaluate((image) => image.decode())
  assert.ok(
    await illustration.evaluate((image) => {
      const panel = image.closest('.inspector-empty')
      const area = panel.getBoundingClientRect()
      const hints = panel.querySelector('.tip').getBoundingClientRect()
      const box = image.getBoundingClientRect()
      return (
        image.alt === '' &&
        !image.draggable &&
        box.top >= hints.bottom &&
        Math.abs(box.left + box.right - area.left - area.right) < 2 &&
        Math.abs(box.top + box.bottom - hints.bottom - area.bottom) < 2
      )
    }),
  )
  const selectData = () => page.locator('.block.dataset header strong').first().click()
  const mp = page.locator('[id="in-data.megapixels"]')
  await selectData()
  assert.equal(await illustration.count(), 0)
  await page.locator('.inspector').getByRole('button', { name: '按MP设置' }).click()
  await mp.fill('0.777777')
  await mp.blur()
  await page.locator('[data-kind=optimizer] .choice-add').click()
  assert.equal(await page.locator('.block').count(), 7)
  await page.waitForTimeout(520)
  await page.reload()
  await page.locator('[data-node=train]').waitFor()
  assert.equal(await page.locator('.block').count(), 7)
  await selectData()
  assert.equal(await mp.inputValue(), '0.777777')
  let downloads = 0
  page.on('download', () => downloads++)
  await page.keyboard.press('Control+s')
  await page.getByText(/已备份到最近草稿/).waitFor()
  assert.equal(downloads, 0)
  const readSaved = await captureSave(page)
  await page.locator('.flowname').click()
  assert.ok(await page.getByRole('button', { name: '导入原生配置', exact: true }).isDisabled())
  await page.locator('.export-workflow').click()
  assert.ok((await readSaved()).name.endsWith('.lpflow.json'))
  const graph = JSON.parse((await readSaved()).content)
  const data = graph.nodes.find((n) => n.kind === 'dataset')
  assert.equal(data.params['data.megapixels'], 0.777777)
  assert.ok(!Object.hasOwn(data.params, 'data.resolution'))
  assert.equal(data.inactive, undefined)
  await page.evaluate(() => {
    window.showSaveFilePicker = async () => {
      throw new DOMException('cancel', 'AbortError')
    }
  })
  await page.locator('.flowname').click()
  await page.locator('.export-workflow').click()
  const text = page.getByLabel('待导出内容')
  assert.equal(await text.count(), 0)
  await page.evaluate(() => {
    window.showSaveFilePicker = undefined
  })
  await page.locator('.flowname').click()
  await page.locator('.export-workflow').click()
  assert.equal(JSON.parse(await text.inputValue()).id, graph.id)
  await page.keyboard.press('Escape')
  await text.waitFor({ state: 'hidden' })
  assert.equal(downloads, 0)
  await page.keyboard.press('Control+o')
  const local = page.locator('dialog.new-workflow')
  await local.getByText('连接本机引擎后可查看已保存的工作流。').waitFor()
  assert.ok(await local.getByRole('button', { name: '已保存', exact: true }).isDisabled())
  await local.getByRole('tab', { name: '导入工作流' }).click()
  assert.ok(await local.getByRole('button', { name: '导入原生配置' }).isDisabled())
  const offline = { ...graph, id: 'offline', name: '离线工作流' }
  await local.locator('input[type=file]').setInputFiles({
    name: 'offline.lpflow.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(offline)),
  })
  await page.locator('.page-tab[aria-selected=true]').getByText(offline.name).waitFor()
  await page.keyboard.press('Control+o')
  await local.locator('.draft-list').getByText(graph.name, { exact: true }).click()
  await local.getByRole('button', { name: '打开工作流', exact: true }).click()
  await page.locator('.page-tab[aria-selected=true]').getByText(graph.name).waitFor()
  assert.deepEqual(requests, [])
  assert.deepEqual(errors, [])
  console.log('PASS file:// no server, no network, icon, offline edits, local save and export')
} finally {
  await chrome.close()
}
