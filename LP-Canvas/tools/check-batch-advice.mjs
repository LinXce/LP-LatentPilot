// Inject a previously measured offer into a real preflight of an isolated fixture.
// Any edits and the second preflight still go through the normal project code.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, loadNative } from './flows.mjs'
const opts = await fixture()
await withPage(async (page) => {
  const seen = [],
    submissions = [],
    reports = []
  page.on('request', (request) => {
    if (request.method() !== 'POST') return
    if (request.url().endsWith('/checks')) seen.push(request.postDataJSON().flow)
    if (request.url().endsWith('/runs')) submissions.push(request.postDataJSON())
  })
  await page.route('**/api/v1/checks/*', async (route) => {
    const response = await route.fetch()
    const json = await response.json()
    if (json.state === 'ready' && json.scope === 'train') {
      reports.push(json)
      if (json.effective.training.batch_size === 1) {
        const row = (batch, rate, peak) => ({
          batch,
          accumulation: 2 / batch,
          examples: 12,
          steps_per_epoch: json.plan.steps_per_epoch,
          total_steps: json.plan.total_steps,
          dropped: 0,
          partial: false,
          it_per_sec: rate,
          median_it_per_sec: rate,
          peak_reserved_mib: peak,
        })
        json.batch_offer = {
          current: row(1, 1, 6100),
          suggested: row(2, 1.06, 6400),
          measurements: 2,
          goal: 'balanced',
          covered: 8,
          measured_at: Math.round(Date.now() / 1000) - 1200,
          worst_reserved_mib: 6592,
          budget_mib: 8000,
        }
      } else if (json.effective.training.batch_size === 2) {
        const source = {
          examples: json.plan.examples,
          steps_per_epoch: json.plan.steps_per_epoch,
          total_steps: json.plan.total_steps,
          dropped: 0,
          partial: false,
        }
        const gib = 2 ** 30
        json.estimates.schedule = {
          ...json.estimates.schedule,
          available_bytes: 8 * gib,
          planned_bytes: 11 * gib,
          shortfall_bytes: 3 * gib,
        }
        json.batch_offer = {
          goal: 'fit',
          available_bytes: 8 * gib,
          current: { ...source, batch: 2, accumulation: 1, planned_bytes: 11 * gib },
          suggested: { ...source, batch: 1, accumulation: 2, planned_bytes: 7 * gib },
        }
      }
    }
    await route.fulfill({ response, json })
  })
  await loadNative(
    page,
    opts.native
      .replace('resolution = 64', 'resolution = 64\nrepeats = 4')
      .replace('precision = "fp32"', 'precision = "bf16"')
      .replace('device = "cpu"', 'device = "cuda"'),
  )
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const dialog = page.locator('dialog.check')
  const offer = dialog.locator('.batch-advice')
  await button('预检').click()
  await offer.waitFor({ timeout: 7000 }).catch(async (e) => {
    throw Error((await dialog.innerText()).slice(0, 390) + ' ' + e)
  })
  await offer.locator('summary').click()
  assert.match(await offer.innerText(), /1 × 2.*2 × 1.*平均速度 \+6%.*6592 MiB/s)
  for (const w of [375, 1240]) {
    await page.setViewportSize({ width: w, height: 860 })
    assert(await offer.evaluate((el) => el.scrollWidth <= el.clientWidth + 1))
    if (process.env.LP_LIGHT_TEST)
      await offer.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, 'batch-advice-' + w + '.png') })
  }
  await button('应用批次并重新预检', offer).click()
  await offer.waitFor({ state: 'hidden' })
  await dialog.locator('.check-tag.ready').waitFor()
  assert.equal(seen.length, 2)
  assert.equal(reports.length, 2)
  const before = reports[0].effective
  assert.deepEqual(reports[1].effective, {
    ...before,
    training: { ...before.training, batch_size: 2, gradient_accumulation_steps: 1 },
  })
  assert.deepEqual(
    seen[0].nodes.filter((n) => n.kind !== 'train'),
    seen[1].nodes.filter((n) => n.kind !== 'train'),
  )
  assert.equal(reports[0].plan.total_steps, reports[1].plan.total_steps)
  const estimate = dialog.getByRole('region', { name: '批次显存建议' })
  await estimate.waitFor()
  assert.match(await estimate.innerText(), /估算.*11.*7.*8/s)
  assert.doesNotMatch(await estimate.innerText(), /平均速度|同配置实测 ·/)
  await page.setViewportSize({ width: 375, height: 860 })
  assert(await estimate.evaluate((el) => el.scrollWidth <= el.clientWidth + 1))
  if (process.env.LP_LIGHT_TEST)
    await estimate.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, 'batch-memory-fit.png') })
  await button('应用批次并重新预检', estimate).click()
  await offer.waitFor()
  assert.deepEqual(reports.at(-1).effective, before)
  await page.setViewportSize({ width: 1240, height: 860 })
  await page.keyboard.press('Escape')
  await page.keyboard.press('Control+z')
  await page.keyboard.press('Control+z')
  await button('预检').click()
  await offer.waitFor()
  assert.deepEqual(reports.at(-1).effective, before)
  assert.equal(submissions.length, 0)
  console.log(
    'PASS batch advice keeps policy, changes two values, rechecks, never submits and rolls back in one edit',
  )
}, opts)
