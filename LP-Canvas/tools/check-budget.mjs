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
  const orig = (await work(opts.native)).flow
  const w = templates.find((t) => t.title.startsWith('批次规划')).create()
  const node = (k) => w.nodes.find((n) => n.kind === k)
  for (const k of ['model', 'subset', 'dataset', 'train', 'output', 'adapter'])
    node(k).params = orig.nodes.find((n) => n.kind === k).params
  delete node('train').params['training.gradient_accumulation_steps']
  const runtime = orig.nodes.find((n) => n.kind === 'runtime')
  Object.assign(runtime.params, {
    'runtime.prefetch_batches': 1,
    'runtime.vae_batch_size': 2,
    'runtime.text_encoder_batch_size': 2,
  })
  w.nodes.push(runtime)
  w.edges.push(link(runtime.id, 'train', 'runtime'))
  w.nodes = layout(w)
  await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), w)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  const select = async (kind) => {
    await page.locator('button[title="适应视图 (F)"]').click()
    await page
      .locator('.block.' + kind + ' header strong')
      .first()
      .click()
  }
  const fill = async (k, val) => {
    const f = page.locator('[id="in-' + k + '"]')
    await f.fill(val)
    await f.blur()
  }
  const check = async () => {
    await page.locator('.check-tag.ready,.check-tag.failed').waitFor()
    assert.ok(!(await page.locator('.check-tag.failed').count()), await page.locator('.check').innerText())
    assert.match(await page.locator('.token-stats summary').innerText(), /中位数 4.*P95 5.*最长 5/)
    assert.match(await page.locator('.batch-stats').innerText(), /34 Token/)
  }
  await select('batch')
  assert.match(await page.locator('.batch-upper').innerText(), /4 × 2 = 8/)
  await fill('training.max_batch_tokens', '34')
  for (const k of ['statistics', 'plan_preview']) {
    await select(k)
    await page.locator('.block.' + k + ' .outline').click()
    await check()
    assert.equal(await page.getByRole('button', { name: '排队运行', exact: true }).count(), 0)
    if (k === 'plan_preview') {
      const control = page.getByRole('spinbutton', { name: '参考速度' })
      await control.fill('0.5')
      assert.match(await page.locator('.duration strong').innerText(), /4 步约 8 秒/)
      await page.screenshot({ path: 'local/budget-report.png' })
    }
    await click('返回画布')
  }
  await page.locator('.topbar .primary').click()
  await check()
  const report = await page.locator('.batch-stats').innerText()
  assert.match(report, /全程样本曝光 12 次/)
  await click('排队运行')
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  const result = JSON.parse(await readFile(resolve(row.directory, 'result.json'), 'utf8'))
  assert.equal(result.trained_examples, 12)
  const timing = page.locator('.performance')
  await timing.locator('summary').click()
  assert.match(await timing.innerText(), /本次更新 4 步/)
  assert.ok((await timing.innerText()).includes((4 / result.update_seconds).toFixed(2) + ' it/s'))
  await click('日志')
  const plan = page.locator('.log-line.memory_plan details')
  await plan.locator('summary').click()
  assert.match(await plan.innerText(), /内存计划/)
  assert.match(await plan.innerText(), /selected_offload_blocks/)
  assert.equal(actual.training.max_batch_tokens, 34)
  assert.equal(actual.training.token_bucketing, true)
  assert.equal(actual.training.dynamic_batch_size, true)
  assert.equal(actual.runtime.vae_batch_size, 2)
  assert.equal(actual.runtime.text_encoder_batch_size, 2)
  assert.equal(actual.runtime.prefetch_batches, 1)
  console.log('PASS read-only reports, mixed batch schedule, step timing, CPU cache and sample exposures')
}, opts)
