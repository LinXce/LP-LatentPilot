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
  assert.equal(await page.locator('.block').count(), 6)
  assert.equal(await page.locator('.topbar .primary').isDisabled(), true)
  assert.ok(await page.evaluate(() => document.querySelector('.brand img').naturalWidth > 0))
  await page.locator('[data-kind=optimizer] .choice-add').click()
  assert.equal(await page.locator('.block').count(), 7)
  await page.waitForTimeout(520)
  await page.reload()
  await page.locator('[data-node=train]').waitFor()
  assert.equal(await page.locator('.block').count(), 7)
  const file = page.waitForEvent('download')
  await page.locator('.flowname').click()
  assert.ok(await page.getByRole('button', { name: '导入原生配置', exact: true }).isDisabled())
  await page.locator('.save').click()
  assert.ok((await file).suggestedFilename().endsWith('.lpflow.json'))
  assert.deepEqual(requests, [])
  assert.deepEqual(errors, [])
  console.log('PASS file:// no server, no network, icon, offline edits, local save and export')
} finally {
  await chrome.close()
}
