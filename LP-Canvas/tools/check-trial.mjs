import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, loadNative, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, parent = page) => parent.getByRole('button', { name, exact: true })
  const native =
    opts.native.replace('save_every = 2', 'save_every = 1\nwarmup_steps = 1') +
    '\n[sample]\nprompts = ["red", "orange"]\nseed=77\nwidth=64\nheight=64\nsteps=2\nevery_steps=1\nat_start=true\n'
  await loadNative(page, native)
  const active = page.locator('.page-tab[aria-selected=true]')
  const source = await active.getAttribute('aria-label')
  const pages = page.locator('.page-tab')
  const initial = await pages.count()
  await button('训练准备').click()
  const trial = page.locator('dialog.prepare details.trial')
  await trial.locator('summary').click()
  const length = trial.getByLabel('试跑步数')
  const submit = button('创建试跑副本', trial)
  await length.fill('5')
  assert.ok(await submit.isDisabled())
  await length.fill('2')
  const sample = trial.getByLabel('结束时采样 1 张')
  assert.equal(await sample.isChecked(), false)
  await sample.check()
  const field = trial.getByLabel('试跑采样提示词')
  assert.equal(await field.inputValue(), 'red')
  await field.fill(' ')
  assert.ok(await submit.isDisabled())
  await field.fill('blue')
  await trial.screenshot({ path: 'local/short-training.png' })
  await submit.click()
  await page.locator('dialog.prepare').waitFor({ state: 'detached' })
  assert.equal(await pages.count(), initial + 1)
  assert.equal(await active.getAttribute('aria-label'), source + ' · 试跑')
  assert.equal((await api('/runs')).runs.length, 0)
  await button('预检并运行').click()
  const run = await waitUntil(async () => {
    const problem = page.locator('dialog.check:has(.check-tag:is(.failed,.blocked,.download,.expired))')
    if (await problem.isVisible()) throw Error(await problem.innerText())
    const { runs } = await api('/runs')
    assert.ok(runs.length <= 1)
    return runs[0] && ['succeeded', 'failed', 'canceled'].includes(runs[0].status) && runs[0]
  })
  assert.equal(run.name, 'trial-same')
  assert.equal(run.status, 'succeeded', run.error)
  const { config } = JSON.parse(await readFile(resolve(run.directory, 'resolved.json'), 'utf8'))
  assert.equal(config.training.schedule, 'constant')
  assert.equal(config.training.max_steps, 2)
  assert.equal(config.training.warmup_steps, 0)
  assert.equal(config.sample.seed, 77)
  assert.equal(config.sample.guidance, 1)
  const { result } = await api('/runs/' + run.id)
  assert.ok(result.metrics.update_changes > 0)
  for (const key of ['samples', 'exports', 'checkpoints']) {
    assert.equal(result[key].length, 1, key)
    assert.equal(result[key][0].step, 2, key)
  }
  assert.equal(result.integrity, 'verified')
  await page.getByRole('tab', { name: source, exact: true }).click()
  await button('训练准备').click()
  assert.equal(await page.locator('dialog.prepare .output-name input').inputValue(), 'same')
  await trial.locator('summary').click()
  await sample.check()
  assert.equal(await field.inputValue(), 'red')
  console.log(
    'Short training copy, single final sample, weights and checkpoint verified, original tab intact.',
  )
}, opts)
