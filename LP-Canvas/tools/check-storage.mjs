import assert from 'node:assert/strict'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

// The default tiny MOSS block is deliberately too narrow. For the positive
// case supply an aligned LP_FIXTURE with dim=128, ffn_dim=256 or larger.
const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  await api('/queue', { paused: true })
  await loadNative(page, opts.native)
  const key = 'runtime.base_storage'
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const runtime = page.locator('.block.runtime')
  await runtime.press('Enter')
  await button('展开训练面板').click()
  const panel = page.locator('.training-panel')
  await panel.getByLabel('搜索训练参数', { exact: true }).fill(key)
  const control = panel.locator('[data-parameter="' + key + '"] select').first()
  assert.equal(await control.inputValue(), 'native')
  await control.selectOption('nvfp4')
  assert.equal(await control.inputValue(), 'nvfp4')
  await button('返回画布', panel).click()
  await button('预检').click()
  const dialog = page.locator('dialog.check')
  await dialog.locator('.check-tag.ready,.check-tag.failed').waitFor()
  if (await dialog.locator('.check-tag.failed').count()) {
    assert.notEqual(process.env.LP_FIX_MODE, 'nvfp4')
    assert.match(await dialog.innerText(), /NVFP4.*对齐/)
    assert.equal(await dialog.locator('button').filter({ hasText: '排队运行' }).count(), 0)
    console.log('PASS guards unaligned blocks before preparing a run')
    return
  }
  const line = dialog.locator('.projection-storage')
  assert.match(await line.innerText(), /加载后\s*NVFP4/)
  assert.match(await line.innerText(), /个加载时量化/)
  assert.doesNotMatch(await line.innerText(), /计划使用 NVFP4 补偿前向/)
  await button('原生 TOML', dialog).click()
  const native = await dialog.locator('pre').innerText()
  assert.match(native, /base_storage = "nvfp4"/)
  await button('排队运行', dialog).click()
  await page.locator('[data-status=queued]').waitFor()
  const id = await page.locator('.run-body').getAttribute('data-current')
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.config.runtime.base_storage, 'nvfp4')
  assert.equal(snapshot.config.runtime.nvfp4_forward, false)
  assert.equal(snapshot.config.training.precision, 'fp32')
  assert.equal(snapshot.native.trim(), native.trim())
  assert.equal((await api('/runs/' + id)).status, 'queued')
  console.log('PASS load-time NVFP4, unchanged compute precision, paused snapshot matches effective config')
}, opts)
