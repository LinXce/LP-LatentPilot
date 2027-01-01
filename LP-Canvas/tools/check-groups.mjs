import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http } from './flows.mjs'
import { withPage } from './with-engine.mjs'
import { templates } from '../src/flow/templates.ts'
import { layout } from '../src/flow/visual.ts'
import { link } from '../src/flow/graph.ts'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const original = (await work(opts.native)).flow
  const w = templates.find((t) => t.title.startsWith('分组 LoRA')).create()
  for (const kind of ['model', 'subset', 'dataset', 'output', 'train'])
    w.nodes.find((n) => n.kind === kind).params = original.nodes.find((n) => n.kind === kind).params
  const runtime = original.nodes.find((n) => n.kind === 'runtime')
  w.nodes.push(runtime)
  w.edges.push(link(runtime.id, 'train', 'runtime'))
  w.nodes = layout(w)
  await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), w)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const select = async (k) => {
    await page.locator('button[title="适应视图 (F)"]').click()
    await page
      .locator('.block.' + k + ' header strong')
      .first()
      .click()
  }
  const field = (k) => page.locator('[id="in-' + k + '"]')
  const fill = async (k, v) => {
    await field(k).fill(v)
    await field(k).blur()
  }
  await select('new_lora')
  await page.getByRole('button', { name: '收起更多参数' }).waitFor()
  const plan = page.locator('.layer-plan')
  assert.match(await plan.innerText(), /252 个投影/)
  // FP32 weights, gradients and one Muon momentum buffer.
  const mib = ((26_836_992 * 3 * 4) / 2 ** 20).toFixed(1)
  assert.ok((await plan.innerText()).includes(mib + ' MiB'))
  assert.equal(await field('lora.blocks').count(), 0)
  assert.ok(await field('lora.mod_alpha').isDisabled())
  await fill('lora.rank', '4')
  await fill('lora.alpha', '8')
  await fill('lora.mod_rank', '2')
  await fill('lora.mod_alpha', '4')
  await fill('lora.up_lr_ratio', '3')
  await select('layer_group')
  await fill('lora.rank', '')
  assert.equal(await field('lora.rank').getAttribute('placeholder'), '继承 4')
  await fill('lora.alpha', '6')
  await fill('lora.blocks', '1')
  assert.match(await plan.innerText(), /89 个投影/)
  await field('lora.targets').selectOption('ffn')
  await page
    .getByText(/重复选择第 1 层的 ffn_up_gate/)
    .first()
    .waitFor()
  await field('lora.targets').selectOption('attention')
  assert.match(await plan.innerText(), /89 个投影/)
  await page.locator('.topbar .primary').click()
  await page.locator('.check-tag.ready,.check-tag.failed').waitFor()
  assert.equal(await page.locator('.check-tag.failed').count(), 0, await page.locator('.check').innerText())
  const estimates = page.locator('.group-estimate')
  assert.equal(await estimates.count(), 3)
  assert.match(await estimates.first().innerText(), /Rank 4 · Alpha 6/)
  const map = page.locator('.layer-map')
  assert.match(await map.innerText(), /上投影 × 3/)
  const cells = map.locator('td button')
  assert.equal(await cells.count(), 12)
  await cells.first().click()
  assert.match(await map.locator('.caption').innerText(), /第 0 层 · q/)
  await page.keyboard.press('ArrowRight')
  assert.match(await map.locator('.caption').innerText(), /第 1 层 · q/)
  await estimates.first().click()
  await map.locator('td button.dim').first().waitFor()
  await map.screenshot({ path: 'local/ranges.png' })
  await estimates.last().click()
  assert.match(await map.locator('.caption').innerText(), /共享调制层/)
  await page.screenshot({ path: 'local/group-report.png' })
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  await click('原生 TOML')
  const submitted = await page.locator('.check pre').innerText()
  assert.match(submitted, /\[\[lora.groups\]\]/)
  await click('排队运行')
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.native.trim(), submitted.trim())
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  assert.equal(snapshot.config.training.optimizer, 'muon')
  assert.equal(actual.training.optimizer, 'muon')
  assert.deepEqual(actual.lora, snapshot.config.lora)
  assert.equal(actual.lora.up_lr_ratio, 3)
  assert.equal(actual.lora.mod_rank, 2)
  assert.deepEqual(actual.lora.groups[0], {
    blocks: [1],
    targets: 'attention',
    alpha: 6,
    learning_rate: 0.00003,
  })
  const state = JSON.parse(
    await readFile(resolve(row.directory, 'checkpoints/step_00000002/state.json'), 'utf8'),
  )
  assert.equal(state.optimizer_name, 'muon')
  assert.equal(state.optimizer_groups.length, 6)
  assert.equal(state.params.length, 18)
  assert.ok(state.params.includes('shared_block_modulation.up'))
  assert.ok(!state.params.includes('layers.0.proj.q.down'))
  console.log(
    'PASS grouped LoRA browser, inherited values, plan, TOML, worker, optimizer groups and modulation',
  )
}, opts)
