import { captureSave } from './save-picker.mjs'
import { withPage } from './with-engine.mjs'
import { fixture, http, loadNative, waitUntil } from './flows.mjs'
import { readFile, readdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import assert from 'node:assert/strict'
const opts = await fixture()
console.log('home', opts.home)
await withPage(async (page, server) => {
  const { api } = await http(server)
  await api('/queue', { paused: true })
  await loadNative(page, opts.native)
  await page.locator('.topbar .primary').click()
  const notice = page.locator('.queue-notice')
  await notice.getByText(/队列已暂停/).waitFor()
  const enqueue = page.getByRole('button', { name: '排队运行', exact: true })
  assert.equal(await enqueue.getAttribute('aria-describedby'), await notice.getAttribute('id'))
  let request
  page.on('request', (r) => {
    if (r.method() === 'POST' && r.url().endsWith('/runs')) request = r.postDataJSON()
  })
  await enqueue.click()
  await page.locator('[data-status=queued]').waitFor()
  const id = await page.locator('.run-body').getAttribute('data-current')
  assert.equal((await api('/runs', request)).id, id)
  await api('/runs', { ...request, allow_download: true }, 409)
  assert.equal((await api('/runs')).total, 1)
  await page.locator('.topbar .primary').click()
  await notice.getByText(/已有 1 个未完成的任务。队列已暂停/).waitFor()
  await page.getByRole('button', { name: '返回画布', exact: true }).click()
  assert.equal((await api('/runs')).total, 1)
  // Once accepted, the run has its own snapshot. Edit the source while it waits.
  const prior = await api('/runs/' + id + '/snapshot')
  assert.deepEqual(prior.flow, request.flow)
  assert.equal(prior.config.training.max_steps, 4)
  const field = page.locator('[id="in-training.max_steps"]')
  await field.fill('63')
  await field.press('Tab')
  await page.keyboard.press('Control+s')
  const form = page.locator('dialog.entry-form')
  await form.getByLabel('名称', { exact: true }).fill('队列提交后的工作流')
  await form.getByRole('button', { name: '保存', exact: true }).click()
  await form.waitFor({ state: 'detached' })
  assert.deepEqual(await api('/runs/' + id + '/snapshot'), prior)
  const canceled = await api('/runs', { ...request, request_id: crypto.randomUUID() })
  await page.locator('[title=刷新任务]').click()
  await page.locator('[data-run="' + canceled.id + '"]').click()
  await page.getByRole('button', { name: '取消排队', exact: true }).click()
  await page.getByRole('button', { name: '确认取消排队', exact: true }).click()
  await page.locator('[data-status=canceled]').waitFor()
  assert.deepEqual((await api('/runs/' + canceled.id + '/snapshot')).flow, request.flow)
  assert.ok(!(await api('/runs/' + canceled.id)).directory)
  const button = (name) => page.getByRole('button', { name, exact: true })
  await button('产物').click()
  await page.locator('.artifacts').getByText('未分配输出目录', { exact: true }).waitFor()
  await page
    .locator('.artifacts')
    .getByText(/任务在排队时已取消/)
    .waitFor()
  assert.equal(await page.locator('.artifacts [title="复制输出目录"]').count(), 0)
  await button('工作流与参数').click()
  await button('导出任务工作流').waitFor()
  const readSaved = await captureSave(page)
  await button('导出训练参数').click()
  assert.equal((await readSaved()).content, prior.native)
  await button('指标').click()
  await page.locator('[data-run="' + id + '"]').click()
  const release = Promise.withResolvers()
  const toggles = []
  await page.route('**/api/v1/queue', async (route) => {
    toggles.push(route.request().postDataJSON())
    await release.promise
    await route.continue()
  })
  const resume = page.locator('[title=继续出队]')
  try {
    await resume.dblclick()
    await waitUntil(async () => toggles.length, 3000)
    assert.ok(await resume.isDisabled())
    await resume.dispatchEvent('click', { detail: 1 })
  } finally {
    release.resolve()
  }
  await page.locator('[data-status=running]').waitFor({ timeout: 100000 })
  assert.deepEqual(toggles, [{ paused: false }])
  await page.unroute('**/api/v1/queue')
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await page.locator('.panel-toggle').click()
  await page.locator('[data-current="' + id + '"]').waitFor()
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  assert.deepEqual(
    row.result.checkpoints.map((c) => c.step),
    [2, 4],
  )
  assert.equal(row.result.integrity, 'verified')
  assert.equal(row.progress.epoch, 2)
  assert.match(await page.locator('.facts').innerText(), /4 \/ 4/)
  assert.equal((await readdir(resolve(opts.home, 'output'))).length, 1)
  const snap = await api('/runs/' + id + '/snapshot')
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8'))
  assert.deepEqual(snap, prior)
  assert.equal(await field.inputValue(), '63')
  assert.deepEqual(
    JSON.parse(await readFile(resolve(row.directory, 'workflow.lpflow.json'), 'utf8')),
    prior.flow,
  )
  assert.equal(await readFile(resolve(row.directory, 'config.toml'), 'utf8'), prior.native)
  assert.ok(row.result.exports.some((f) => f.path.endsWith('.safetensors')))
  const expected = structuredClone(snap.config)
  expected.output.directory = row.directory
  expected.output.parent = ''
  assert.deepEqual(actual.config, expected)
  const ev = await api('/runs/' + id + '/events?limit=1000')
  assert.deepEqual(
    ev.events.map((e) => e.seq),
    Array.from({ length: row.seq }, (_, i) => i + 1),
  )
  assert.deepEqual(
    ev.events.filter((x) => x.event === 'progress').map((p) => p.step),
    [1, 2, 3, 4],
  )
  assert.ok(!JSON.stringify(ev).includes('stage_id'))
  await page.screenshot({ path: 'local/queue.png' })
  assert.ok(
    await page.locator('.stage').evaluate((el) => {
      const r = el.getBoundingClientRect()
      return Array.from(el.querySelectorAll('.block')).every((n) => {
        const b = n.getBoundingClientRect()
        return b.top >= r.top - 1 && b.bottom <= r.bottom + 1
      })
    }),
    'reload with panel should keep auto-fit graph on screen',
  )
  await page.getByRole('button', { name: '日志', exact: true }).click()
  await waitUntil(async () => (await page.locator('.log-line').count()) === row.seq, 10000)
  await page.locator('.panel-toggle').click()
  await page
    .locator('input[type=file]')
    .first()
    .setInputFiles(resolve(row.directory, 'workflow.lpflow.json'))
  await page.waitForFunction(() => document.getElementById('in-training.max_steps')?.value === '4')
  await page.locator('.topbar .primary').click()
  await page.locator('.check-tag.ready').waitFor({ timeout: 30000 })
  await page.getByRole('button', { name: '返回画布', exact: true }).click()
  assert.equal((await api('/runs')).total, 2)
  console.log(
    'PASS queue notice, single resume, idempotent queue, conflict, cancel, reload, metrics and verified archive',
    row.id,
    row.seq,
  )
}, opts)
