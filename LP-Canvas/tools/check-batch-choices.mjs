// Simulate a measured CUDA workload. No operator, speed worker or run is started.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, loadNative } from './flows.mjs'

const opts = await fixture()
await withPage(async (page) => {
  const dialog = page.locator('.speed-dialog')
  const button = (name, root = dialog) => root.getByRole('button', { name, exact: true })
  let calls = 0
  await page.route('**/api/v1/tuning', async (route) => {
    ++calls
    const { goal, effective_batch, target } = route.request().postDataJSON()
    assert.equal(goal, 'balanced')
    assert.equal(effective_batch, 4)
    const row = (batch, speed, peak) => ({
      id: 'batch_' + batch,
      batch,
      accumulation: 4 / batch,
      changes: {},
      training: { batch_size: batch, gradient_accumulation_steps: 4 / batch },
      it_per_sec: speed,
      images_per_sec: speed * 4,
      median_it_per_sec: speed,
      peak_reserved_mib: peak,
      peak_allocated_mib: peak - 180,
      steps_per_epoch: 3,
      total_steps: 30,
      examples: 9,
      dropped: 0,
      partial: true,
    })
    const saving = {
      reference: 'batch_4',
      saved_mib: 512,
      rate_ratio: 0.99,
      median_ratio: 0.99,
      threshold: 0.98,
    }
    await route.fulfill({
      json: {
        id: 'choices',
        phase: 'complete',
        target,
        budget_gib: 8,
        selection_budget_mib: 7168,
        machine: { device: 'cuda', name: '测试显卡' },
        work: {
          effective_batch,
          goal,
          bucket: [1024, 1024],
          batch: 1,
          accumulation: 1,
          requested_accumulation: 1,
          covered_batches: 9,
          total_batches: 9,
          warmup: 2,
          measured: 5,
          source_plan: {
            batch: 1,
            accumulation: 1,
            steps_per_epoch: 9,
            total_steps: 90,
            examples: 9,
            dropped: 0,
            partial: false,
          },
        },
        original_training: { batch_size: 1, gradient_accumulation_steps: 1 },
        recommended: 'batch_2',
        saving,
        batch_choices: {
          throughput: { id: 'batch_4' },
          balanced: { id: 'batch_2', saving },
          memory: { id: 'batch_1' },
        },
        results: [row(1, 0.91, 6048), row(2, 0.99, 6400), row(4, 1, 6912)],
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
  await button('本机测速', page.locator('.inspector')).click()
  await button('自动批次').click()
  await dialog.getByRole('spinbutton').fill('4')
  await button('开始测速').click()
  await dialog.getByText('沿用本次结果，切换目标无需重新测速。').waitFor()
  const rows = dialog.locator('.speed-row')
  const verify = async (i) => {
    assert.equal(calls, 1)
    assert.match(await rows.nth(i).innerText(), /推荐/)
    assert.equal(await rows.nth(i).getAttribute('aria-pressed'), 'true')
    assert.equal(await dialog.locator('[role=alert]').count(), 0, await dialog.innerText())
    assert.match(await dialog.innerText(), /有效批量上限 1 → 4，每轮步数 9 → 3，总步数 90 → 30/)
    assert.equal((await dialog.innerText()).includes('已保留显存峰值少 512 MiB'), i === 1)
  }
  await verify(1)
  for (const [label, i] of [
    ['最大吞吐', 2],
    ['最低显存', 0],
    ['均衡', 1],
  ]) {
    await button(label).click()
    await verify(i)
  }
  for (const width of [1440, 373]) {
    await page.setViewportSize({ width, height: 850 })
    await button('均衡').scrollIntoViewIfNeeded()
    assert(await dialog.evaluate((d) => d.scrollWidth <= d.clientWidth + 1))
    if (process.env.LP_LIGHT_TEST)
      await dialog.screenshot({
        path: resolve(process.env.LP_LIGHT_TEST, 'batch-choices-' + width + '.png'),
      })
  }
  console.log(
    'PASS batch goal switch reuses the same report, reports changed exposure and fits narrow widths',
  )
}, opts)
