// Isolated preflight and synthetic memory counters. Never launch GPU work.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { fixture, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'
const opts = await fixture()
await withPage(async (page) => {
  const GiB = 2 ** 30
  const button = (name) => page.getByRole('button', { name, exact: true })
  let constraint = { limit: 'commit', allocatable: 2.5 * GiB }
  await page.route('**/api/v1/devices', (route) =>
    route.fulfill({
      json: {
        memory: { total: 32 * GiB, used: 20 * GiB, ...constraint },
        gpus: [{ index: 0, name: '测试显卡', memory: { used: GiB, total: 8 * GiB }, watts: 25 }],
      },
    }),
  )
  let limit = true
  await page.route('**/api/v1/checks/*', async (route) => {
    const response = await route.fetch()
    const json = await response.json()
    if (json.state === 'ready') {
      json.models.projections = {
        source: limit ? { BF16: 8, W4A8: 4 } : { BF16: 12 },
        quantized: limit ? 8 : 0,
        preserved: limit ? 4 : 0,
        text_source: { 'W4A8 ConvRot': 200, BF16: 3 },
        count: 12,
        loaded: limit ? { NVFP4: 8, W4A8: 4 } : { BF16: 12 },
      }
      Object.assign(json.estimates.schedule, { dynamic_offload: true, depth: 8, planned_blocks: 2 })
      Object.assign(
        json.estimates.schedule,
        limit
          ? { prefetch_host_limited: true }
          : { prefetch_host_bytes: 128 * 2 ** 20, prefetch_staging: true },
      )
    }
    await route.fulfill({ response, json })
  })
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const detail = page.getByRole('dialog', { name: '设备监控' })
  for (const [w, kind, pattern] of [
    [1440, 'commit', /Windows.*2\.50 GiB/],
    [380, 'cgroup', /Linux.*2\.50 GiB/],
  ]) {
    constraint = { ...constraint, limit: kind }
    await page.setViewportSize({ width: w, height: 840 })
    await button('设备监控').click()
    await detail.getByText(pattern).waitFor({ timeout: 6000 })
    assert.match(await detail.innerText(), /20.0 \/ 32.0 GiB/)
    assert(await detail.evaluate((d) => d.scrollWidth <= d.clientWidth + 1))
    if (process.env.LP_LIGHT_TEST)
      await detail.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, 'host-' + w + '.png') })
    await button('关闭设备监控').click()
  }
  await page.setViewportSize({ width: 1320, height: 820 })
  await loadNative(
    page,
    opts.native
      .replace('precision = "fp32"', 'precision = "bf16"')
      .replace('device = "cpu"', 'device = "cuda"\ncompute_mode = "fast_bf16"\noffload_blocks = 2'),
  )
  const schedule = page.getByRole('region', { name: '显存调度' })
  for (const constrained of [true, false]) {
    limit = constrained
    await button('预检').click()
    await schedule.waitFor({ timeout: 6000 }).catch(async (e) => {
      throw Error((await page.locator('dialog.check').innerText()).slice(0, 220) + ' ' + e)
    })
    assert.match(await schedule.innerText(), constrained ? /系统内存余量不足/ : /双缓冲暂存.*128/)
    const profile = page.locator('dialog.check .projection-storage').first()
    assert.match(await profile.innerText(), /文本编码器\s+W4A8 ConvRot × 200 \+ BF16 × 3/)
    if (constrained && process.env.LP_SHOT)
      await profile.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, 'text-format.png') })
    assert.match(
      await schedule.innerText(),
      constrained ? /NVFP4、W4A8 冻结投影/ : /没有可单独迁移的量化投影/,
    )
    await page.keyboard.press('Escape')
  }
  console.log(
    'PASS host headroom, Windows and Linux counters, compact monitor and preflight transfer preview',
  )
}, opts)
