// Explicit opt-in only. The local manifest points to synthetic test TOMLs and a dedicated home.
import { withPage } from './with-engine.mjs'
import { readFile, writeFile } from 'node:fs/promises'
import { http, waitUntil, loadNative } from './flows.mjs'
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { createHash } from 'node:crypto'

const opts = JSON.parse(await readFile(process.argv[2], 'utf8'))
const builtIn = JSON.parse(await readFile(new URL('../src/catalog.json', import.meta.url), 'utf8'))
const subset = new Set(process.argv.slice(3))
const failures = []
assert.ok(
  !subset.size || [...subset].every((name) => opts.configs.some((c) => c.name === name)),
  'unknown matrix case',
)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const cap = await api('/capabilities')
  assert.equal(cap.engine_version, builtIn.capabilities.engine_version)
  assert.equal((await api('/runs?active=true')).total, 0)
  for (const c of opts.configs) {
    if (subset.size && !subset.has(c.name)) continue
    console.log('checking', c.name)
    await loadNative(page, await readFile(c.path, 'utf8'), false)
    await page.locator('.topbar .primary').click()
    await page.locator('.check-tag:not(.checking)').waitFor({ timeout: 160000 })
    if (!(await page.locator('.check-tag.ready').count())) {
      const error = await page.locator('.check').innerText()
      console.log('check failed', error.slice(0, 450))
      failures.push(c.name)
      await page.keyboard.press('Escape')
      continue
    }
    const pending = page.waitForResponse(
      (r) => r.request().method() === 'POST' && r.url().endsWith('/runs'),
      { timeout: 60000 },
    )
    await page.getByRole('button', { name: '排队运行', exact: true }).click()
    const response = await pending,
      submitted = await response.json()
    assert.ok(response.ok(), JSON.stringify(submitted.error))
    const id = submitted.id
    console.log('started', c.name, id)
    const row = await waitUntil(async () => {
      const r = await api('/runs/' + id)
      return ['succeeded', 'failed', 'stopped', 'interrupted'].includes(r.status) && r
    }, 1800000)
    const snapshot = await api('/runs/' + id + '/snapshot')
    const events = (await api('/runs/' + id + '/events?limit=1000')).events
    const steps = events.filter((e) => e.event === 'progress')
    await writeFile(
      resolve(opts.evidence || opts.home, 'matrix-' + c.name + '.json'),
      JSON.stringify({ row, snapshot, events }, null, 2),
    )
    console.log(
      c.name,
      row.status,
      steps.length,
      JSON.stringify(row.result?.metrics),
      row.error?.slice(-450),
    )
    if (row.status !== 'succeeded') {
      failures.push(c.name)
      await page.locator('.panel-toggle').click()
      continue
    }
    assert.equal(row.base_model, c.model)
    assert.equal(row.adapter, c.method)
    assert.equal(row.plan.total_steps, c.steps)
    assert.equal(steps.length, c.steps)
    assert.equal(row.result.integrity, 'verified')
    assert.equal(snapshot.config.data.max_tokens, 4097)
    if (c.computeMode) {
      assert.equal(snapshot.config.runtime.compute_mode, c.computeMode)
      assert.equal(events.find((e) => e.event === 'training')?.compute_mode, c.computeMode)
      assert.ok(steps.every((e) => Number.isFinite(e.loss) && e.it_per_sec > 0))
    }
    if (c.name.includes('long'))
      assert.ok(events.some((e) => e.event === 'tokens' && e.longest === 4097 && e.limit === 4097))
    assert.equal(events.filter((e) => e.event === 'download').length, 0)
    assert.ok(row.result.exports.length && row.result.checkpoints.length)
    assert.equal(row.result.metrics.sample_errors, 0)
    for (const item of row.result.exports) {
      const file = await readFile(resolve(row.directory, item.path))
      assert.equal(createHash('sha256').update(file).digest('hex'), item.sha256)
    }
    if (c.name === 'base-lora') {
      assert.ok(row.result.exports.some((f) => f.ema))
      assert.ok(row.result.samples.length === 1 && row.result.samples[0].ema)
    }
    await page
      .locator('.run-body[data-current="' + id + '"][data-status=succeeded]')
      .waitFor({ timeout: 15000 })
    await page.getByRole('button', { name: '产物', exact: true }).click()
    await page.locator('.artifact-item').first().waitFor()
    await page.screenshot({ path: 'local/matrix-' + c.name + '.png' })
    await page.locator('.panel-toggle').click()
  }
  assert.deepEqual(failures, [])
  console.log('PASS matrix and export integrity')
}, opts)
