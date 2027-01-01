// Dedicated, opt-in hardware QA. This submits a real continuation in the supplied test home.
import { readFile, writeFile, stat } from 'node:fs/promises'
import { resolve } from 'node:path'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
import { waitUntil, http } from './flows.mjs'

const opts = JSON.parse(await readFile(process.argv[2], 'utf8'))
const previous = opts.existing
const start = opts.start
assert.ok(
  opts.home && opts.evidence && Number.isInteger(start) && start > 0 && /^[a-f0-9]{32}$/.test(previous),
)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name) => page.getByRole('button', { name, exact: true })
  assert.equal((await api('/runs?active=true')).total, 0)
  const origin = await api('/runs/' + previous)
  const saved = await api('/runs/' + previous + '/artifacts')
  const goal = origin.plan.total_steps
  assert.ok(goal > start && goal <= 1000 && saved.checkpoints.some((c) => c.step === start))
  const signature = async () =>
    Promise.all(
      [...saved.checkpoints, ...saved.exports, ...saved.samples].map(async (f) => {
        const path = resolve(
          origin.directory,
          f.path,
          ...(f.path.startsWith('checkpoints/') ? ['manifest.json'] : []),
        )
        const state = await stat(path)
        return [
          state.size,
          state.mtimeMs,
          createHash('sha256')
            .update(await readFile(path))
            .digest('hex'),
        ]
      }),
    )
  const before = await signature()
  await page.locator('.panel-toggle').click()
  await page.locator('[data-run="' + previous + '"]').click()
  await button('产物').click()
  await page
    .locator('.artifact-item')
    .filter({ hasText: '第 ' + start + ' 步' })
    .getByText('从此续训', { exact: true })
    .click()
  await page.locator('.branch-info').filter({ hasText: '来源' }).waitFor({ timeout: 30000 })
  await page.locator('.topbar .primary').click()
  await page.locator('.check-tag.ready').waitFor({ timeout: 180000 })
  const message = await page.locator('.starting-mode').innerText()
  assert.ok(message.includes('下一步 ' + (start + 1)) && message.includes('总目标 ' + goal))
  const result = page.waitForResponse((r) => r.request().method() === 'POST' && r.url().endsWith('/runs'), {
    timeout: 60000,
  })
  await button('排队运行').click()
  const { id } = await (await result).json()
  assert.ok(id && id !== previous)
  console.log('resume', id, 'from', start, 'to', goal)
  await page.locator('.run-body[data-current="' + id + '"]').waitFor()
  await button('查看运行画布').click()
  await button('回到草稿').waitFor({ timeout: 30000 })
  const row = await waitUntil(async () => {
    const item = await api('/runs/' + id)
    return ['succeeded', 'stopped', 'failed', 'interrupted'].includes(item.status) && item
  }, 1800000)
  assert.equal(row.status, 'succeeded', row.error)
  assert.equal(row.start_step, start)
  assert.equal(row.result.integrity, 'verified')
  assert.notEqual(row.directory, origin.directory)
  const updates = await api('/runs/' + id + '/events?metrics=true&limit=1000')
  const baseline = await api('/runs/' + previous + '/events?metrics=true&limit=1000')
  const keys = ['step', 'epoch', 'grad_norm', 'lr', 'loss', 'total_steps']
  const values = (rows) => rows.map((e) => keys.map((k) => e[k]))
  assert.deepEqual(
    updates.events.map((e) => e.step),
    Array.from({ length: goal - start }, (_, i) => start + i + 1),
  )
  assert.deepEqual(values(updates.events), values(baseline.events.filter((e) => e.step > start)))
  assert.deepEqual(await signature(), before)
  assert.equal((await api('/runs?active=true')).total, 0)
  await page.locator('.run-body[data-status=succeeded]').waitFor()
  await page.screenshot({ path: 'local/resumed.png' })
  await writeFile(
    resolve(opts.evidence, 'resume-' + id + '.json'),
    JSON.stringify(
      { id, previous, start, goal, left: origin.directory, right: row.directory, events: updates.events },
      null,
      2,
    ),
    { flag: 'wx' },
  )
  console.log(
    'PASS same target, exact progress, loss, grad norm, learning rate, separate directory, original files untouched',
  )
}, opts)
