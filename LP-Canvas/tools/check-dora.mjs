import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, http, loadNative } from './flows.mjs'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  await loadNative(page, opts.native)
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  const select = async (kind) => {
    await page.locator('button[title="适应视图 (F)"]').click()
    await page.locator('.block.' + kind + ' header strong').click()
  }
  const field = (k) => page.locator('[id="in-' + k + '"]')
  const fill = async (input, s) => {
    await input.fill(s)
    await input.blur()
  }
  await select('adapter')
  const method = field('components.adapter')
  const card = page.locator('.block.adapter')
  const menu = card.locator('[data-param="components.adapter"] select')
  const plus = card.getByRole('switch', { name: '启用 LoRA+' })
  const sidePlus = page.locator('.inspector').getByRole('switch', { name: '启用 LoRA+' })
  assert.deepEqual(await menu.locator('option').allTextContents(), ['LoRA', 'DoRA', 'LoKr', 'LoHa', 'BOFT'])
  assert.equal(await method.inputValue(), 'lora')
  assert.equal(await field('lora.dora').count(), 0)
  assert.equal(await field('lora.dora_lr_ratio').isEnabled(), false)
  await plus.click()
  assert.equal(await field('lora.up_lr_ratio').inputValue(), '2')
  await fill(field('lora.up_lr_ratio'), '3')
  await menu.selectOption('dora')
  assert.equal(await method.inputValue(), 'dora')
  assert.equal(await sidePlus.getAttribute('aria-checked'), 'true')
  await fill(field('lora.dora_lr_ratio'), '0.25')
  await sidePlus.click()
  assert.equal(await plus.getAttribute('aria-checked'), 'false')
  assert.equal(await method.inputValue(), 'dora')
  await method.selectOption('lokr')
  assert.equal(await plus.count(), 0)
  assert.equal(await field('lora.up_lr_ratio').count(), 0)
  await method.selectOption('dora')
  assert.equal(await plus.getAttribute('aria-checked'), 'false')
  await plus.click()
  assert.equal(await field('lora.up_lr_ratio').inputValue(), '3')
  assert.equal(await field('lora.dora_lr_ratio').inputValue(), '0.25')
  const rates = field('lora.block_lr')
  await rates.getByText('添加区间').click()
  await fill(rates.getByLabel('区间 1 结束层'), '0')
  await fill(rates.getByLabel('区间 1 学习率倍率'), '0.5')
  await rates.getByText('添加区间').click()
  await fill(rates.getByLabel('区间 2 结束层'), '1')
  await fill(rates.getByLabel('区间 2 起始层'), '0')
  await page.locator('.field-rejection').filter({ hasText: '已有倍率' }).waitFor()
  await rates.getByLabel('区间 2 起始层').press('Escape')
  assert.equal(await rates.getByLabel('区间 2 起始层').inputValue(), '1')
  await fill(rates.getByLabel('区间 2 学习率倍率'), '1.5')
  await method.selectOption('lora')
  assert.equal(await field('lora.dora_lr_ratio').isEnabled(), false)
  assert.equal(await menu.inputValue(), 'lora')
  await method.selectOption('dora')
  assert.equal(await field('lora.dora_lr_ratio').inputValue(), '0.25')
  await select('output')
  const format = field('output.dora_format')
  assert.equal(await format.inputValue(), 'comfy')
  await format.selectOption('standard')
  assert.equal(await format.inputValue(), 'standard')
  await format.selectOption('comfy')
  await click('预检')
  await page.locator('.check-tag.ready,.check-tag.failed').waitFor()
  assert.equal(await page.locator('.check-tag.failed').count(), 0, await page.locator('.check').innerText())
  const map = page.locator('.layer-map')
  const details = await map.innerText()
  assert.match(details, /DoRA \+ LoRA\+/)
  assert.match(details, /层倍率 × 0.5/)
  assert.match(details, /上投影 0.00015/)
  assert.match(details, /幅度 0.0000125/)
  await map.screenshot({ path: resolve(opts.home, 'dora-map.png') })
  await click('原生 TOML')
  const native = await page.locator('.check pre').innerText()
  assert.match(native, /block_lr/)
  assert.match(native, /adapter\s*=\s*"lora"/)
  assert.match(native, /\bdora\s*=\s*true/)
  assert.match(native, /\bdora_lr_ratio\s*=\s*0\.25/)
  assert.match(native, /\bup_lr_ratio\s*=\s*3\b/)
  if (process.argv.includes('--preflight-only')) {
    assert.equal((await api('/runs')).total, 0)
    console.log('PASS selector, LoRA+ drafts, LoKr switch and DoRA preflight without training')
    return
  }
  await click('排队运行')
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.native.trim(), native.trim())
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  assert.deepEqual(actual.lora, snapshot.config.lora)
  assert.equal(actual.lora.dora, true)
  assert.equal(actual.output.dora_format, 'comfy')
  assert.deepEqual(actual.lora.block_lr, [
    { start: 0, end: 0, ratio: 0.5 },
    { start: 1, end: 1, ratio: 1.5 },
  ])
  const ckpt = JSON.parse(
    await readFile(resolve(row.directory, 'checkpoints', 'step_00000004', 'state.json'), 'utf8'),
  )
  assert.equal(ckpt.dora_comfy, true)
  assert.deepEqual(
    ckpt.optimizer_groups.map((g) => g.lr_scale).sort((a, b) => a - b),
    [0.125, 0.375, 0.5, 1.5, 4.5],
  )
  const meta = JSON.parse(await readFile(resolve(row.directory, 'exports', 'same.json'), 'utf8'))
  assert.equal(meta.lp_dora, 'comfy_base')
  console.log('PASS DoRA, block multipliers, LoRA+ and preflight-to-checkpoint equivalence', id)
}, opts)
