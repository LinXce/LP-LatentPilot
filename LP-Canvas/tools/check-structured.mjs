import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  await loadNative(page, opts.native)
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  const select = async (kind) => {
    await page.locator('button[title="适应视图 (F)"]').click()
    await page.locator('.block.' + kind + ' header strong').click()
  }
  const field = (key) => page.locator('[id="in-' + key + '"]')
  const card = page.locator('.block.adapter')
  const menu = card.locator('[data-param="components.adapter"] select')
  const input = async (k, v) => {
    await field(k).fill(String(v))
    await field(k).blur()
    assert.equal(Number(await field(k).inputValue()), v)
  }
  async function check(method, storage, expected = '块大小 4 · 2 级') {
    await select('runtime')
    const precision = field('runtime.base_storage')
    assert.deepEqual(
      await precision.locator('option').evaluateAll((items) => items.map((it) => it.value)),
      ['native', 'fp16', 'bf16', 'int8', 'fp8', 'nvfp4'],
    )
    await precision.selectOption(storage)
    await click('预检')
    await page.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 30000 })
    assert.equal(
      await page.locator('.check-tag.failed').count(),
      0,
      await page.locator('.check').innerText(),
    )
    const map = page.locator('.layer-map')
    if (!(await map.evaluate((node) => node.open))) await map.locator('summary').click()
    await map.locator('.map-body .ranges').waitFor({ state: 'visible' })
    const details = await map.innerText()
    if (method === 'loha') assert.match(details, /LoHa[\s\S]*Rank 3 · Alpha 6/)
    else {
      assert.ok(details.includes('BOFT') && details.includes(expected), details)
      assert.ok((await page.locator('.submit-summary .plan-heading').innerText()).includes(expected))
    }
    assert.doesNotMatch(details, /完整第二矩阵|undefined|NaN/)
    await click('原生 TOML')
    const toml = await page.locator('.check pre').innerText()
    assert.ok(toml.includes('adapter = "' + method + '"'))
    assert.ok(toml.includes('base_storage = "' + storage + '"'))
    assert.doesNotMatch(toml, /^\[(lora|lokr)\]$/m)
    return toml
  }
  await select('adapter')
  const method = field('components.adapter')
  await menu.selectOption('loha')
  assert.equal(await method.inputValue(), 'loha')
  assert.equal(await card.getByRole('switch', { name: '启用 LoRA+' }).count(), 0)
  await input('loha.rank', 3)
  await input('loha.alpha', 6)
  await method.selectOption('boft')
  assert.equal(await field('loha.rank').count(), 0)
  assert.equal(await card.locator('[data-param="boft.block_size"]').count(), 1)
  const auto = await check('boft', 'bf16', '块大小 8 · 3 级')
  // Resolving the automatic shape for display must not pin this model's
  // effective values in the exported workflow.
  assert.doesNotMatch(auto, /^(block_size|stages) = /m)
  await click('返回画布')
  await select('adapter')
  await input('boft.block_size', 4)
  await input('boft.stages', 2)
  await input('boft.constraint', 0.15)
  await menu.selectOption('loha')
  assert.equal(await field('loha.rank').inputValue(), '3')
  const first = await check('loha', 'fp16')
  assert.match(first, /^rank = 3$/m)
  assert.doesNotMatch(first, /^\[boft\]$/m)
  await click('返回画布')
  await select('adapter')
  await method.selectOption('boft')
  assert.equal(await field('boft.constraint').inputValue(), '0.15')
  const second = await check('boft', 'bf16')
  assert.match(second, /^block_size = 4$/m)
  assert.match(second, /^stages = 2$/m)
  assert.match(second, /^constraint = 0\.15$/m)
  assert.doesNotMatch(second, /^\[loha\]$/m)
  if (!process.argv.includes('--preflight-only')) {
    await click('排队运行')
    await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
    const id = await page.locator('.run-body').getAttribute('data-current')
    const run = await api('/runs/' + id)
    assert.equal(run.status, 'succeeded', run.error)
    const saved = await api('/runs/' + id + '/snapshot')
    assert.equal(saved.native.trim(), second.trim())
    const cfg = JSON.parse(await readFile(resolve(run.directory, 'resolved.json'), 'utf8')).config
    assert.deepEqual(cfg.boft, saved.config.boft)
    assert.equal(cfg.boft.constraint, 0.15)
    assert.equal(cfg.runtime.base_storage, 'bf16')
    assert.equal(cfg.components.adapter, 'boft')
    assert.equal(
      JSON.parse(await readFile(resolve(run.directory, 'exports/same.json'), 'utf8')).adapter,
      'boft',
    )
  }
  console.log('PASS LoHa / BOFT, independent drafts, storage options and native configuration')
}, opts)
