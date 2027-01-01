import { withPage } from './with-engine.mjs'
import { fixture, loadNative, http } from './flows.mjs'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
const pkg = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8'))
const builtIn = JSON.parse(await readFile(new URL('../src/catalog.json', import.meta.url), 'utf8'))
const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name) => page.getByRole('button', { name, exact: true })
  await loadNative(page, opts.native.replace('name = "same"', 'name = "private-name-qa"'))
  await page.locator('.connection').click()
  const save = page.waitForEvent('download')
  await button('导出诊断').click()
  const text = await readFile(await (await save).path(), 'utf8')
  const report = JSON.parse(text)
  assert.equal(report.canvas, pkg.version)
  assert.equal(report.environment.engine_version, builtIn.capabilities.engine_version)
  assert.ok(report.environment.dependencies.torch)
  assert.ok(
    !/private-name-qa|[A-Z]:\\\\|qa-run-|imports_|token"|executable|@data_|negative_prompt/.test(text),
  )
  await page.keyboard.press('Escape')
  const caps = await api('/capabilities')
  await page.route('**/api/v1/capabilities', (r) =>
    r.fulfill({ json: { ...caps, features: caps.features.filter((f) => f !== 'control') } }),
  )
  await page.waitForTimeout(450)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await page.locator('.topbar .primary').click()
  await page.locator('.check-tag.ready').waitFor()
  await page.getByText(/服务缺少训练控制能力/).waitFor()
  assert.equal(await page.locator('.check .primary').count(), 0)
  await page.keyboard.press('Escape')
  await page.route('**/api/v1/session', (r) => r.fulfill({ json: { api: 2, token: 'incompatible' } }))
  await page.reload()
  await page.getByText('离线编辑', { exact: true }).waitFor()
  assert.ok(await page.locator('.topbar .primary').isDisabled())
  await page.locator('.connection').click()
  await page
    .getByText(/本地接口版本不兼容/)
    .first()
    .waitFor()
  await page.keyboard.press('Escape')
  const previous = await page.locator('.block').count()
  await page.locator('[data-kind=chart]').click()
  assert.equal(await page.locator('.block').count(), previous + 1)
  assert.equal((await api('/runs')).total, 0)
  console.log('PASS diagnostic data boundary, missing control, API v2 fallback and offline edit')
}, opts)
