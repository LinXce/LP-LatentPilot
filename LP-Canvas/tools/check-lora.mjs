import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http } from './flows.mjs'
import { withPage } from './with-engine.mjs'
import { templates } from '../src/flow/templates.ts'
import { layout } from '../src/flow/visual.ts'
import { link, newBlock } from '../src/flow/graph.ts'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const original = (await work(opts.native)).flow
  const w = templates.find((t) => t.title.startsWith('新建 LoRA')).create()
  for (const kind of ['model', 'subset', 'dataset', 'output', 'train']) {
    w.nodes.find((n) => n.kind === kind).params = original.nodes.find((n) => n.kind === kind).params
  }
  const train = w.nodes.find((n) => n.kind === 'train')
  delete train.params['training.gradient_accumulation_steps']
  const runtime = original.nodes.find((n) => n.kind === 'runtime')
  w.nodes.push(runtime, newBlock('optimizer', 0, 0, {}, 'optimizer'))
  w.edges.push(link(runtime.id, 'train', 'runtime'), link('optimizer', 'train', 'optimizer'))
  w.nodes = layout(w)
  await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), w)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  const field = (k) => page.locator('[id="in-' + k + '"]')
  const select = async (k) => {
    await page.locator('button[title="适应视图 (F)"]').click()
    await page
      .locator('.block.' + k + ' header strong')
      .first()
      .click()
  }
  const fill = async (k, val) => {
    await field(k).fill(val)
    await field(k).blur()
  }
  await select('new_lora')
  await page.getByRole('button', { name: '收起更多参数' }).waitFor()
  await fill('lora.rank', '4')
  await fill('lora.alpha', '8')
  await field('lora.down_init').selectOption('weight_svd_nodc')
  await fill('lora.svd_drop_loud', '1')
  await fill('lora.calibration_samples', '2')
  await field('lora.down_init').selectOption('kaiming')
  assert.ok(await field('lora.svd_drop_loud').isDisabled())
  assert.equal(await field('lora.svd_drop_loud').inputValue(), '0')
  await field('lora.down_init').selectOption('weight_svd_nodc')
  assert.equal(await field('lora.svd_drop_loud').inputValue(), '1')
  assert.equal(await field('lora.calibration_samples').inputValue(), '2')
  await select('layers')
  assert.equal(await field('lora.blocks').inputValue(), '10-41')
  await fill('lora.blocks', '0-1')
  await click('第 0 层')
  assert.equal(await field('lora.blocks').inputValue(), '1')
  await field('lora.targets').selectOption('custom')
  await page.locator('.pick-projections button').filter({ hasText: /^Q$/ }).click()
  await page
    .locator('.pick-projections button')
    .filter({ hasText: /^ffn_down$/ })
    .click()
  await page.screenshot({ path: 'local/lora-layers.png' })
  await select('optimizer')
  await page.getByRole('button', { name: '收起更多参数' }).waitFor()
  await field('training.optimizer').selectOption('muon')
  assert.ok(await field('training.beta1').isDisabled())
  await fill('training.ns_steps', '3')
  await select('batch')
  await page.locator('[id="field-training.batch_size"] .field-head').click({ button: 'right' })
  await page.locator('.block.value').waitFor()
  await fill('training.batch_size', '2')
  await page.locator('.topbar .primary').click()
  await page.locator('.check-tag.ready,.check-tag.failed').waitFor()
  assert.equal(await page.locator('.check-tag.failed').count(), 0, await page.locator('.check').innerText())
  await click('原生 TOML')
  const submitted = await page.locator('.check pre').innerText()
  assert.match(submitted, /batch_size = 2/)
  assert.match(submitted, /optimizer = "muon"/)
  await click('排队运行')
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.native.trim(), submitted.trim())
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  assert.equal(actual.lora.down_init, 'weight_svd_nodc')
  assert.equal(actual.lora.svd_drop_loud, 1)
  assert.deepEqual(actual.lora.blocks, [1])
  assert.deepEqual(actual.lora.projections, ['q', 'ffn_down'])
  assert.equal(actual.training.optimizer, 'muon')
  assert.equal(actual.training.ns_steps, 3)
  assert.equal(actual.training.batch_size, 2)
  assert.deepEqual(actual.lora, snapshot.config.lora)
  assert.deepEqual(actual.training, snapshot.config.training)
  console.log(
    'PASS Canvas layer grid, shared value, SVD, automatic channel calibration, Muon, submitted snapshot and actual worker config',
  )
}, opts)
