import assert from 'node:assert/strict'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  await api('/queue', { paused: true })
  await loadNative(
    page,
    opts.native
      .replace('precision = "fp32"', 'precision = "bf16"')
      .replace('device = "cpu"', 'device = "cuda"\ncompute_mode = "fast_bf16"\nbase_storage = "fp8"'),
  )
  const key = 'runtime.fp8_gemm'
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const field = page.locator('[id="in-' + key + '"]')
  const block = (kind) => page.locator('.block.' + kind)
  await block('runtime').locator('header strong').click()
  await button('展开训练面板').click()
  const form = page.locator('.training-panel')
  await form.getByLabel('搜索训练参数', { exact: true }).fill(key)
  const compact = form.locator('[data-parameter="' + key + '"] select').first()
  assert.equal(await compact.inputValue(), 'off')
  await compact.selectOption('forward')
  await button('返回画布', form).click()
  await block('runtime').locator('header strong').click()
  await button('拆出融合算子').click()
  await block('kernels').waitFor()
  await button('全部拆分').click()
  await block('int8_kernel').press('Enter')
  const search = page.getByPlaceholder('搜索参数 / 原生字段')
  await search.fill('FP8')
  assert.equal(await field.inputValue(), 'forward')
  await field.selectOption('full')
  assert.equal(await field.inputValue(), 'full')
  await search.fill('')
  await page.locator('.topbar .primary').click()
  const check = page.locator('dialog.check')
  await check.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 30000 })
  if (await check.locator('.check-tag.failed').count()) {
    assert.match(await check.innerText(), /SM 8\.9/)
    console.log('PASS unsupported GPU declined at preflight')
    return
  }
  assert.match(await check.locator('.projection-storage').innerText(), /计划使用 FP8 前向与输入梯度/)
  await button('原生 TOML', check).click()
  const native = await check.locator('pre').innerText()
  assert.ok(native.includes('fp8_gemm = "full"') && native.includes('base_storage = "fp8"'))
  await button('排队运行', check).click()
  await page.locator('[data-status=queued]').waitFor()
  const id = await page.locator('.run-body').getAttribute('data-current')
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.config.runtime.fp8_gemm, 'full')
  assert.equal(snapshot.config.runtime.compute_mode, 'fast_bf16')
  assert.equal(snapshot.config.training.precision, 'bf16')
  assert.deepEqual(
    snapshot.flow.nodes.filter((n) => key in n.params).map((n) => n.kind),
    ['int8_kernel'],
  )
  assert.equal(snapshot.native.trim(), native.trim())
  assert.equal((await api('/runs/' + id)).status, 'queued')
  console.log('PASS default off, training panel, split low-precision node, preflight and paused snapshot')
}, opts)
