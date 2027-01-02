import assert from 'node:assert/strict'
import { fixture, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
await withPage(async (page) => {
  await page.setViewportSize({ width: 1680, height: 1000 })
  const inspector = page.locator('.inspector')
  const block = (kind) => page.locator('.block.' + kind)
  const pick = async (kind) => block(kind).locator('header strong').click()
  const field = (key) => inspector.locator('[id="in-' + key + '"]')
  const inline = (kind, key) =>
    block(kind)
      .locator('[data-param="' + key + '"] select')
      .first()
  async function split(host, part) {
    await pick(host)
    const toggle = inspector.locator('.module-bar [aria-expanded]')
    if ((await toggle.getAttribute('aria-expanded')) === 'false') await toggle.click()
    await inspector.locator('[data-module="' + part + '"]').click()
    await block(host)
      .locator('[data-pin="' + part + '"].plugged')
      .waitFor()
    await pick(part)
  }
  async function number(key, value) {
    await field(key).fill(String(value))
    await field(key).blur()
    assert.equal(await field(key).inputValue(), String(value))
  }
  await loadNative(
    page,
    opts.native
      .replace('rank = 4', 'rank = 16')
      .replace('[training]', '[training]\noptimizer = "muon"')
      .replace('precision = "fp32"', 'precision = "bf16"')
      .replace('device = "cpu"', 'device = "cuda"\ncompute_mode = "fast_int8"\nbase_storage = "int8"'),
  )

  const switchTo = async (kind, key, value) => {
    await pick(kind)
    await field(key).selectOption(value)
  }
  // A compact node must retain the inactive LoRA draft even when LoKr owns the branch.
  await switchTo('runtime', 'runtime.lora_down', 'shared_int8')
  await switchTo('adapter', 'components.adapter', 'lokr')
  await switchTo('runtime', 'runtime.compute_mode', 'fast_bf16')
  await switchTo('adapter', 'components.adapter', 'lora')
  await pick('runtime')
  const down = field('runtime.lora_down')
  assert.ok(!(await down.count()) || (await down.isDisabled()))
  await switchTo('adapter', 'components.adapter', 'lokr')
  await switchTo('runtime', 'runtime.compute_mode', 'fast_int8')
  await switchTo('adapter', 'components.adapter', 'lora')
  await pick('runtime')
  assert.equal(await down.inputValue(), 'shared_int8')
  await down.selectOption('legacy')

  await split('runtime', 'lora_kernel')
  await field('runtime.lora_backward').selectOption('legacy')
  assert.equal(await field('runtime.lokr_mix').count(), 0)
  await split('runtime', 'ffn_kernel')
  await number('runtime.ffn_chunk_rows', 2048)
  await pick('adapter')
  await field('components.adapter').selectOption('lokr')
  // The test transformer is 32 channels wide. Full W2 avoids an oversized rank.
  await number('lokr.rank', 0)
  await number('lokr.factor', 8)
  await pick('lora_kernel')
  assert.equal(await field('runtime.lora_backward').count(), 0)
  assert.equal(await field('runtime.lokr_projection').inputValue(), 'auto')
  await inline('lora_kernel', 'runtime.lokr_mix').selectOption('legacy')
  assert.equal(await field('runtime.lokr_mix').inputValue(), 'legacy')
  await inspector.screenshot({ path: 'local/acceleration-lokr.png', animations: 'disabled' })
  await pick('ffn_kernel')
  assert.equal(await field('runtime.ffn_chunk_rows').count(), 0)
  await field('runtime.ffn_gate_cache').waitFor()

  await split('optimizer', 'muon_kernel')
  await field('training.muon_momentum_precision').selectOption('int8')
  assert.equal(await field('training.adamw_update').count(), 0)
  await pick('optimizer')
  await field('training.optimizer').selectOption('adamw')
  await pick('muon_kernel')
  assert.equal(await field('training.muon_momentum_precision').count(), 0)
  await field('training.adamw_update').selectOption('legacy')
  assert.equal(await inline('muon_kernel', 'training.adamw_update').inputValue(), 'legacy')
  await inspector.screenshot({ path: 'local/acceleration-adamw.png', animations: 'disabled' })
  const check = page.locator('dialog.check')
  await page.locator('.topbar .primary').click()
  await check.locator('.check-tag.ready, .check-tag.failed').waitFor({ timeout: 30000 })
  assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
  const candidates = check.locator('.operator-candidates')
  await candidates.locator('summary').click()
  for (const [key, expectation] of [
    ['lokr_mix', /已关闭/],
    ['lokr_projection', /可尝试/],
    ['convrot', /普通 INT8/],
    ['adamw_update', /已关闭/],
    ['muon_update', /优化器不适用/],
  ])
    assert.match(await candidates.locator('[data-operator="' + key + '"]').innerText(), expectation)
  await candidates.screenshot({ path: 'local/acceleration-candidates.png', animations: 'disabled' })
  // Capturing a long candidate list can temporarily hide the WebView.
  assert.equal(await inspector.count(), 1, 'preflight capture must preserve the inspector')
  await check.getByRole('button', { name: '原生 TOML', exact: true }).click()
  const toml = await check.locator('pre').innerText()
  assert.match(toml, /lokr_mix = "legacy"/)
  assert.match(toml, /adamw_update = "legacy"/)
  assert.doesNotMatch(
    toml,
    /lora_backward = "legacy"|muon_momentum_precision = "int8"|ffn_chunk_rows = 2048/,
  )
  await check.getByRole('button', { name: '返回画布', exact: true }).click()
  await pick('optimizer')
  await field('training.optimizer').selectOption('muon')
  await pick('muon_kernel')
  assert.equal(await field('training.muon_momentum_precision').inputValue(), 'int8')
  await pick('adapter')
  await field('components.adapter').selectOption('lora')
  await pick('lora_kernel')
  assert.equal(await field('runtime.lora_backward').inputValue(), 'legacy')
  await pick('ffn_kernel')
  assert.equal(await field('runtime.ffn_chunk_rows').inputValue(), '2048')
  console.log(
    'PASS LoRA / LoKr and Muon / AdamW switch independently, header-aware manual preflight and TOML',
  )
}, opts)
