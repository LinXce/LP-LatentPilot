import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, loadNative, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
assert.match(opts.native, /device = "cpu"/)
assert.match(opts.native, /max_steps = 4\b/)
await withPage(async (page, server) => {
  const { api } = await http(server)
  await loadNative(page, opts.native.replace('[training]', '[training]\nlearning_rate = 0.00013'))
  const field = (key) => page.locator('.inspector [id="in-training.' + key + '"]')
  const card = (key) => page.locator('.block.optimizer [data-param="training.' + key + '"]')
  const button = (name) => page.getByRole('button', { name, exact: true })
  const completed = new Set()
  const folders = new Set()
  const kinds = ['adamw8bit', 'lion8bit', 'adafactor', 'prodigy']
  for (const kind of kinds) {
    await page.locator('button[title="适应视图 (F)"]').click()
    await page.locator('.block.optimizer header strong').click()
    await field('optimizer').waitFor()
    const select = card('optimizer').locator('select').first()
    assert.equal(await select.locator('option').count(), 7)
    if (kind === 'adamw8bit') {
      await select.selectOption('prodigy')
      assert.equal(await field('learning_rate').inputValue(), '1')
      await field('learning_rate').fill('0.7')
      await field('learning_rate').blur()
      await field('optimizer').selectOption('adamw')
      assert.equal(await field('learning_rate').inputValue(), '0.00013')
      await select.selectOption('prodigy')
      assert.equal(await field('learning_rate').inputValue(), '0.7')
      await page.locator('.inspector [data-parameter="training.learning_rate"] .modified').click()
      assert.equal(await field('learning_rate').inputValue(), '1')
    }
    await select.selectOption(kind)
    const multiplier = kind === 'prodigy'
    const rate = multiplier ? 1 : 0.00013
    assert.equal(await field('optimizer').inputValue(), kind)
    assert.equal(Number(await field('learning_rate').inputValue()), rate)
    assert.equal(Number(await card('learning_rate').locator('input').first().inputValue()), rate)
    assert.equal(await field('eps').isDisabled(), kind === 'lion8bit')
    assert.equal(await field('beta2').isDisabled(), kind === 'adafactor')
    assert.equal(await field('adafactor_clip_threshold').count(), Number(kind === 'adafactor'))
    assert.equal(await field('prodigy_d_coef').count(), Number(multiplier))
    if (kind === 'adamw8bit') {
      const search = page.getByPlaceholder('搜索参数 / 原生字段')
      await search.fill('AdamW 8-bit')
      await field('optimizer').waitFor()
      assert.equal(await field('beta2').count(), 0)
      await search.fill('')
    }
    if (multiplier) {
      assert.match(await card('learning_rate').innerText(), /学习率倍率/)
      await field('prodigy_d_coef').fill('1.3')
      await field('prodigy_d_coef').blur()
    }
    if (kind === 'adafactor') {
      await field('adafactor_clip_threshold').fill('1.4')
      await field('adafactor_clip_threshold').blur()
    }
    await page.locator('.topbar .primary').click()
    const check = page.locator('dialog.check')
    await check.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 30000 })
    assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
    if (multiplier) assert.match(await check.locator('.submit-summary').innerText(), /学习率倍率 1/)
    await button('原生 TOML').click()
    const submitted = await check.locator('pre').innerText()
    assert.ok(submitted.includes('optimizer = "' + kind + '"'))
    if (multiplier) assert.doesNotMatch(submitted, /adafactor_clip_threshold/)
    await button('排队运行').click()
    const job = await waitUntil(async () => (await api('/runs')).runs.find((r) => !completed.has(r.id)))
    completed.add(job.id)
    const row = await waitUntil(async () => {
      const current = await api('/runs/' + job.id)
      return ['failed', 'stopped', 'succeeded'].includes(current.status) && current
    })
    assert.equal(row.status, 'succeeded', JSON.stringify(row.error))
    assert.equal(row.result.integrity, 'verified')
    assert.ok(!folders.has(row.directory))
    folders.add(row.directory)
    const snapshot = await api('/runs/' + job.id + '/snapshot')
    const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
    assert.equal(snapshot.native.trim(), submitted.trim())
    assert.deepEqual(snapshot.config.training, actual.training)
    assert.equal(actual.training.optimizer, kind)
    assert.equal(actual.training.learning_rate, rate)
    assert.equal(actual.training.prodigy_d_coef, multiplier ? 1.3 : 1)
    assert.equal(actual.training.adafactor_clip_threshold, kind === 'adafactor' ? 1.4 : 1)
    console.log('PASS', kind, 'inline, inspector, native, queue, worker and final checkpoint')
  }
}, opts)
