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
  const task = async () => {
    await page.locator('button[title="适应视图 (F)"]').click()
    await page.locator('.block.train header strong').click()
    await page.locator('.training-stages').waitFor()
  }
  const field = (k) => page.locator('[id="in-' + k + '"]')
  const fill = async (k, v) => {
    await field(k).fill(v)
    await field(k).blur()
  }
  await task()
  await page.locator('.training-stages').getByText('添加训练阶段').click()
  assert.equal(await field('training.max_steps').inputValue(), '4')
  assert.equal(await field('training.learning_rate').inputValue(), '')
  assert.equal(await field('training.schedule').inputValue(), '')
  await fill('training.max_steps', '2')
  await fill('training.learning_rate', '0.003')
  await field('lora.targets').selectOption('attention')
  await task()
  assert.equal(await field('training.max_steps').count(), 0)
  await click('移除末段')
  assert.equal(await field('training.max_steps').inputValue(), '4')
  await page.locator('[title="撤销 (Ctrl Z)"]').click()
  await page.locator('.training-stages .stage-link').waitFor()
  await page.locator('.training-stages').getByText('添加训练阶段').click()
  assert.equal(await field('training.max_steps').inputValue(), '2')
  await fill('training.learning_rate', '0.001')
  await field('training.schedule').selectOption('cosine')
  await field('training.schedule').selectOption('')
  await field('training.stage_optimizer').selectOption('inherit')
  await task()
  assert.equal(await page.locator('.training-stages .stage-link').count(), 2)
  await page.locator('.topbar .primary').click()
  await page.locator('.check-tag.ready,.check-tag.failed').waitFor()
  assert.equal(await page.locator('.check-tag.failed').count(), 0, await page.locator('.check').innerText())
  const stages = page.locator('.stage-plan .phase')
  await page.getByText(/2 个训练阶段 · 学习率与预热按段设置/).waitFor()
  assert.equal(await stages.count(), 2)
  assert.match(await stages.first().innerText(), /1–2 步[\s\S]*0\.003/)
  assert.match(await stages.last().innerText(), /继承重叠参数/)
  await page.screenshot({ path: 'local/training-stages.png' })
  await click('原生 TOML')
  const native = await page.locator('.check pre').innerText()
  assert.ok(native.includes('stages'))
  await click('排队运行')
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  assert.equal(row.progress.stage_index, 2)
  assert.equal(row.progress.stage_step, 2)
  assert.ok(row.progress.stage_inherited > 0)
  assert.equal(row.progress.step, 4)
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.native.trim(), native.trim())
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  assert.deepEqual(actual.training.stages, snapshot.config.training.stages)
  assert.deepEqual(
    actual.training.stages.map((s) => s.learning_rate),
    [0.003, 0.001],
  )
  assert.equal(actual.training.stages[1].schedule, undefined)
  console.log(
    'PASS stage insertion, duration parking, detach/undo, inherited values, preflight, native and post-transition metrics',
  )
}, opts)
