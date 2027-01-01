import assert from 'node:assert/strict'
import { fixture, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
await withPage(async (page) => {
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const host = page.locator('.block.runtime')
  const inspector = page.locator('.inspector')
  const compact = host.locator('.strategy-picker select')
  const full = inspector.locator('.strategy-picker select')
  const field = (k) => inspector.locator('[id="in-runtime.' + k + '"]')
  const inline = host.locator('[data-param="runtime.compute_mode"] select')
  const pick = async (kind) =>
    page
      .locator('.block.' + kind)
      .locator('header strong')
      .click()
  const details = inspector.locator('.acceleration-details')
  await page.setViewportSize({ width: 1600, height: 1000 })
  // Importing old native values is a manual choice. CUDA stops at preflight.
  await loadNative(
    page,
    opts.native
      .replace('rank = 4', 'rank = 16')
      .replace('precision = "fp32"', 'precision = "bf16"')
      .replace(
        'device = "cpu"',
        'device = "cuda"\ncompute_mode = "fast_int8"\nbase_storage = "int8"\nvram_budget_gib = 6.0',
      ),
  )
  await pick('runtime')
  assert.equal(await full.inputValue(), 'custom')
  const checkpoint = inspector.locator('[data-parameter="training.gradient_checkpointing"] select')
  assert.equal(await checkpoint.inputValue(), 'true')
  assert.equal(await compact.locator('option').count(), 6)
  await compact.selectOption('auto')
  assert.equal(await full.inputValue(), 'auto')
  assert.equal(await checkpoint.inputValue(), 'auto')
  await checkpoint.selectOption('false')
  await full.selectOption('speed')
  assert.equal(await checkpoint.inputValue(), 'false')
  await checkpoint.selectOption('auto')
  await full.selectOption('auto')
  const preference = field('adaptive_cache_policy')
  assert.equal(await preference.inputValue(), 'balanced')
  await preference.selectOption('memory')
  assert.equal(await field('adaptive_cache').inputValue(), '')
  assert.equal(await inline.inputValue(), 'fast_int8')
  await full.selectOption('precision')
  assert.equal(await inline.inputValue(), 'fast_bf16')
  await full.selectOption('auto')
  assert.equal(await inline.inputValue(), 'fast_int8')
  await inline.selectOption('')
  assert.equal(await field('compute_mode').inputValue(), '')
  await field('compute_mode').selectOption('deterministic')
  assert.equal(await inline.inputValue(), 'deterministic')
  await inline.selectOption('')
  assert.equal(await field('compute_mode').inputValue(), '')
  const splitInputs = inspector.locator('.module-bar [aria-expanded]')
  assert.equal(await splitInputs.getAttribute('aria-expanded'), 'false')
  await splitInputs.click()
  await button('全部拆分', inspector).click()
  await page.locator('.block.precision').waitFor()
  await pick('precision')
  assert.equal(await field('compute_mode').inputValue(), '')
  await field('compute_mode').selectOption('deterministic')
  assert.equal(await field('compute_mode').inputValue(), 'deterministic')
  await field('compute_mode').selectOption('')
  await pick('runtime')
  await button('全部合并', inspector).click()
  await page.locator('.block.precision').waitFor({ state: 'detached' })
  assert.equal(await inline.inputValue(), '')
  assert.equal(await preference.inputValue(), 'memory')
  await splitInputs.click()
  await field('compute_mode').selectOption('fast_int8')
  await button('查看方案', inspector).click()
  await details.waitFor()
  assert.match(await details.innerText(), /预估方案/)
  assert.match(await details.innerText(), /6\.0 GiB/)
  await page.screenshot({ path: 'local/acceleration-compact.png' })
  const list = inspector.locator('.module-bar [aria-expanded]')
  assert.equal(await list.getAttribute('aria-expanded'), 'false')
  await list.click()
  await page.screenshot({ path: 'local/acceleration-details.png' })
  await button('展开训练面板').click()
  const panel = page.locator('.training-panel')
  const panelSelect = panel.locator('.strategy-picker select')
  assert.equal(await panelSelect.inputValue(), 'auto')
  const panelCheckpoint = panel.locator('[data-parameter="training.gradient_checkpointing"] select')
  assert.equal(await panelCheckpoint.inputValue(), 'auto')
  await panelCheckpoint.selectOption('true')
  const cachePolicy = panel.locator('[data-parameter="runtime.adaptive_cache_policy"] select')
  assert.equal(await cachePolicy.inputValue(), 'memory')
  await cachePolicy.selectOption('speed')
  await panelSelect.selectOption('memory')
  await button('返回画布', panel).click()
  assert.equal(await full.inputValue(), 'memory')
  assert.equal(await checkpoint.inputValue(), 'true')
  await checkpoint.selectOption('auto')
  await full.selectOption('auto')
  assert.equal(await preference.inputValue(), 'speed')
  await page.emulateMedia({ colorScheme: 'dark' })
  await page.evaluate(() => {
    for (const [key, newValue] of [
      ['lp.canvas.design', 'minimal'],
      ['lp.canvas.theme', 'system'],
    ]) {
      localStorage.setItem(key, newValue)
      window.dispatchEvent(new StorageEvent('storage', { key, newValue }))
    }
  })
  await page.locator('html[data-design="minimal"][data-theme="dark"]').waitFor()
  await page.screenshot({ path: 'local/acceleration-dark.png' })
  const toggle = (kind) => inspector.locator('[data-module="' + kind + '"]')
  const variants = [
    ['int8_kernel', 'int8_gemm', 'legacy'],
    ['transfer', 'weight_prefetch', 'off'],
    ['attention_kernel', 'attention_backend', 'efficient'],
    ['lora_kernel', 'lora_backward', 'legacy'],
    ['ffn_kernel', 'ffn_chunk_rows', '2048'],
    ['norm_kernel', 'norm_rope', 'legacy'],
  ]
  for (const [kind, key, value] of variants) {
    if ((await list.getAttribute('aria-expanded')) === 'false') await list.click()
    await toggle(kind).click()
    await host.locator('[data-pin="' + kind + '"].plugged').waitFor()
    await pick(kind)
    const control = field(key)
    if (key === 'ffn_chunk_rows') {
      await control.fill(value)
      await control.blur()
    } else await control.selectOption(value)
    assert.equal(await control.inputValue(), value)
    await pick('runtime')
  }
  assert.equal(await host.locator('.pin.in.plugged').count(), variants.length)
  assert.equal(await page.locator('.block.kernels,.block.precision').count(), 0)
  assert.deepEqual(
    (await inspector.locator('.module-section').allTextContents()).map((label) => label.replace(/\s/g, '')),
    ['训练算子6/6', '精度与缓存0/2'],
  )
  await page.screenshot({ path: 'local/acceleration-parallel.png' })
  const check = page.locator('dialog.check')
  await page.locator('.topbar .primary').click()
  await check.locator('.check-tag.ready, .check-tag.failed').waitFor({ timeout: 30000 })
  assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
  const schedule = check.locator('.placement-review')
  assert.match(await schedule.innerText(), /自动\s*·/)
  assert.match(await schedule.innerText(), /激活卸载需要保留梯度检查点|手动 FFN 分块需要保留梯度检查点/)
  const plan = check.locator('.acceleration-details')
  await plan.locator(':scope > summary').click()
  await plan.locator('.locked summary').click()
  assert.match(await plan.locator('.locked p').innerText(), /权重预取/)
  assert.doesNotMatch(await plan.locator('.locked p').innerText(), /LoKr/)
  assert.match(await plan.innerText(), /智能自动/)
  assert.match(await plan.innerText(), /6\.0 GiB/)
  await plan.locator('.operator-candidates summary').click()
  assert.match(await plan.locator('[data-operator="norm_rope"]').innerText(), /已关闭/)
  assert.match(await plan.locator('[data-operator="lora_forward"]').innerText(), /可尝试/)
  assert.match(await plan.locator('[data-operator="lokr_mix"]').innerText(), /微调算法不适用/)
  assert.match(await plan.locator('[data-operator="convrot"]').innerText(), /普通 INT8/)
  assert.match(await plan.locator('[data-operator="ffn_chunks"]').innerText(), /未超过分块上限/)
  await plan.locator('.operator-candidates summary').click()
  await page.screenshot({ path: 'local/acceleration-preflight.png' })
  await button('原生 TOML', check).click()
  const toml = await check.locator('pre').innerText()
  assert.doesNotMatch(toml, /acceleration\s*=/)
  assert.match(toml, /adaptive_cache_policy\s*=\s*"speed"/)
  for (const [, key, value] of variants)
    assert.ok(toml.includes(key + ' = ' + (key === 'ffn_chunk_rows' ? value : JSON.stringify(value))), key)
  assert.match(toml, /activation_cache_mib = 0/)
  assert.match(toml, /auto_checkpoint = true/)
  assert.doesNotMatch(toml, /gradient_checkpointing = false/)
  await button('返回画布', check).click()
  await button('全部合并', inspector).click()
  await page.locator('.block.int8_kernel').waitFor({ state: 'detached' })
  assert.equal(await host.locator('.pin.in.plugged').count(), 0)
  await page.keyboard.press('Control+z')
  await page.locator('.block.int8_kernel').waitFor()
  assert.equal(await host.locator('.pin.in.plugged').count(), variants.length)
  console.log(
    'PASS acceleration policies, reversible overrides, six parallel inputs, candidate reasons, preflight TOML, merge and undo',
  )
}, opts)
