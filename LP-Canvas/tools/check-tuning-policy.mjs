// Exercise the result display with a fixed report. Do not start a speed worker.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, loadNative } from './flows.mjs'

const opts = await fixture()
await withPage(async (page) => {
  const dialog = page.locator('.speed-dialog')
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  let calls = 0
  await page.route('**/api/v1/tuning', async (route) => {
    ++calls
    const { target } = route.request().postDataJSON()
    const row = (id, changes, speed, peak) => ({
      id,
      changes,
      it_per_sec: speed,
      images_per_sec: speed,
      median_it_per_sec: speed,
      peak_reserved_mib: peak,
      peak_allocated_mib: peak - 200,
      setup_seconds: 0.1,
    })
    return route.fulfill({
      json: {
        id: 'synthetic',
        target,
        phase: 'complete',
        cached: true,
        optimized: true,
        budget_gib: 8,
        selection_budget_mib: 7168,
        selection_strategy: 'auto',
        machine: { device: 'cuda', name: '测试显卡', total_mib: 8192 },
        work: {
          bucket: [1024, 1024],
          batch: 1,
          accumulation: 1,
          requested_accumulation: 1,
          warmup: 2,
          measured: 5,
        },
        recommended: 'midpoint',
        saving: {
          reference: 'current',
          saved_mib: 512,
          rate_ratio: 0.985,
          median_ratio: 0.985,
          threshold: 0.98,
        },
        results: [
          row('current', {}, 1, 6912),
          row('midpoint', { activation_cache_mib: 128 }, 0.985, 6400),
          row('attention', { attention_backend: 'flash' }, 1.2, 7424),
        ],
      },
    })
  })
  await loadNative(
    page,
    opts.native
      .replace('precision = "fp32"', 'precision = "bf16"')
      .replace('device = "cpu"', 'device = "cuda"\ncompute_mode = "fast_bf16"\nvram_budget_gib = 8.0'),
  )
  await page.locator('.block.runtime header strong').click()
  await page.locator('.inspector .strategy-picker select').selectOption('auto')
  await button('本机测速', page.locator('.inspector')).click()
  await button('开始测速', dialog).click()
  await dialog.getByText(/已保留显存峰值少 512 MiB/).waitFor()
  assert.equal(calls, 1)
  const rows = dialog.locator('.speed-row')
  assert.match(await rows.nth(1).innerText(), /推荐/)
  assert.match(await rows.nth(2).innerText(), /超出预算/)
  assert.match(await dialog.innerText(), /配置 8 GiB.*本次上限 7.00 GiB.*平均速度 -1.5%.*中位速度 -1.5%/s)
  assert.equal((await dialog.innerText()).split('512 MiB').length, 2)
  await rows.nth(2).click()
  assert.doesNotMatch(await dialog.innerText(), /中位速度 -1.5%/)
  await rows.nth(1).click()
  assert.equal(await dialog.locator('[role="alert"]').count(), 0, await dialog.innerText())
  for (const width of [1440, 373]) {
    await page.setViewportSize({ width, height: 830 })
    await dialog.locator('.speed-notes').last().scrollIntoViewIfNeeded()
    assert(await dialog.evaluate((d) => d.scrollWidth <= d.clientWidth + 1))
    if (process.env.LP_LIGHT_TEST)
      await dialog.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, 'tuning-' + width + '.png') })
  }
  console.log('PASS cached balanced result, measured rate trade-off, budget and narrow layout')
}, opts)
