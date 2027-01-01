import assert from 'node:assert/strict'
import { readdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, http, loadNative, waitUntil } from './flows.mjs'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const dialog = page.locator('.speed-dialog')
  const active = async () => page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  const prefetch = async () => {
    const w = await active()
    return w.nodes.find((n) => n.id === 'runtime')?.params['runtime.prefetch_batches'] ?? 0
  }
  await loadNative(
    page,
    opts.native.replace('resolution = 64', 'resolution = 128\nbuckets = true\nrepeats = 4'),
  )
  await page.locator('.block.runtime header strong').click()
  await button('本机测速', page.locator('.inspector')).click()
  assert.equal(await dialog.getByRole('checkbox', { name: /自动调优/ }).count(), 0)
  await dialog.getByRole('checkbox', { name: /多分辨率测速/ }).check()
  await button('开始测速').click()
  await page.setViewportSize({ width: 360, height: 720 })
  await page.locator('.inspector').waitFor({ state: 'hidden' })
  await dialog.getByText(/本机实测/).waitFor({ timeout: 90000 })
  await dialog.locator('.speed-row').filter({ hasText: '批次预读' }).click()
  await dialog.locator('.speed-diff').waitFor()
  assert.ok((await dialog.locator('.bucket-rates tbody tr').count()) > 1)
  assert.match(await dialog.locator('.workload').innerText(), /覆盖每轮/)
  assert.match(await dialog.locator('.speed-comparison').innerText(), /与当前设置相比/)
  await page.setViewportSize({ width: 1440, height: 900 })
  await dialog.locator('.speed-diff').waitFor()
  await page.screenshot({ path: 'local/speed-probe.png' })
  assert.equal(await prefetch(), 0)
  assert.equal((await api('/runs')).total, 0)
  assert.deepEqual(await readdir(resolve(opts.home, 'output')), [])
  assert.equal((await readdir(opts.home)).filter((f) => f.startsWith('speed-')).length, 0)
  await button('应用到草稿').click()
  await dialog.waitFor({ state: 'detached' })
  await waitUntil(async () => (await prefetch()) === 2, 5000)
  const flow = await active()
  const { id } = await api('/checks', { flow, target: flow.target })
  const check = await waitUntil(async () => {
    const res = await api('/checks/' + id)
    return res.state !== 'checking' && res
  })
  assert.equal(check.state, 'ready', JSON.stringify(check.error))
  assert.equal(check.effective.runtime.prefetch_batches, 2)
  assert.equal(check.forecast.source, 'probe')
  assert.ok(check.forecast.rate > 0)
  assert.match(check.native, /prefetch_batches = 2/)
  await page.keyboard.press('Control+z')
  await waitUntil(async () => (await prefetch()) === 0, 5000)
  console.log('PASS short CPU tuning, confirmed draft, checked TOML, undo, no queued job or output')
  if (!(await button('展开训练面板').isVisible())) await page.locator('.expand-right').click()
  await button('展开训练面板').click()
  await button('本机测速', page.locator('.training-panel')).click()
  await button('自动批次', dialog).click()
  const amount = dialog.getByLabel('有效批量')
  await amount.fill('1')
  assert.ok(await button('开始测速', dialog).isDisabled())
  await amount.fill('4')
  await button('最大吞吐', dialog).click()
  await dialog.getByRole('checkbox', { name: /分阶段计时/ }).check()
  await button('开始测速', dialog).click()
  await dialog.getByText(/本机实测/).waitFor({ timeout: 90000 })
  assert.equal(await dialog.locator('.speed-row').count(), 3)
  await dialog.locator('.speed-row').filter({ hasText: '2 × 2' }).click()
  await dialog.getByText('单步耗时', { exact: true }).waitFor()
  await page.screenshot({ path: 'local/batch-search.png' })
  await page.setViewportSize({ width: 360, height: 720 })
  assert.ok(await dialog.locator('.modal-content').evaluate((n) => n.scrollWidth <= n.clientWidth + 1))
  await page.setViewportSize({ width: 1440, height: 900 })
  await button('应用到草稿', dialog).click()
  await dialog.waitFor({ state: 'detached' })
  const applied = await waitUntil(async () => {
    const w = await active()
    return w.nodes.some((n) => n.params['training.batch_size'] === 2) && w
  }, 5000)
  const taskCheck = await api('/checks', { flow: applied, target: applied.target })
  const verified = await waitUntil(async () => {
    const r = await api('/checks/' + taskCheck.id)
    return r.state !== 'checking' && r
  })
  assert.equal(verified.state, 'ready')
  assert.equal(verified.effective.training.batch_size, 2)
  assert.equal(verified.effective.training.gradient_accumulation_steps, 2)
  assert.match(verified.native, /batch_size = 2/)
  assert.equal((await api('/runs')).total, 0)
  await page.keyboard.press('Control+z')
  await waitUntil(
    async () => !(await active()).nodes.some((n) => n.params['training.batch_size'] === 2),
    5000,
  )
  console.log('PASS batch search, timing, draft, effective training, undo and no launch')
  await button('本机测速', page.locator('.training-panel')).click()
  await dialog.getByRole('checkbox', { name: /多分辨率测速/ }).check()
  await button('开始测速').click()
  await dialog.getByText(/复用本机记录/).waitFor({ timeout: 60000 })
  await page.setViewportSize({ width: 365, height: 742 })
  await page.screenshot({ path: 'local/speed-probe-small.png' })
  assert.ok(await dialog.locator('.modal-content').evaluate((n) => n.scrollWidth <= n.clientWidth + 1))
  await button('重新测速').click()
  await button('取消测速').click()
  await dialog.getByText(/已取消测速/).waitFor({ timeout: 20000 })
  await page.keyboard.press('Escape')
  await dialog.waitFor({ state: 'hidden' })
  await button('本机测速', page.locator('.training-panel')).click()
  const started = page.waitForResponse((r) => r.url().endsWith('/api/v1/tuning') && r.status() === 202)
  await dialog.getByRole('checkbox', { name: /多分辨率测速/ }).check()
  await button('开始测速').click()
  const job = await (await started).json()
  await button('关闭对话框', dialog).click()
  await dialog.waitFor({ state: 'hidden' })
  await waitUntil(async () => (await api('/tuning/' + job.id)).phase === 'canceled', 20000)
  assert.equal((await readdir(opts.home)).filter((f) => f.startsWith('speed-')).length, 0)
  assert.equal(await prefetch(), 0)
  const task = await work(opts.native)
  await api('/queue', { paused: true })
  const queued = await api('/runs', task)
  await api('/tuning', { flow: task.flow, target: task.target }, 409)
  await api('/storage/preview', { days: 0, kinds: ['text'] }, 409)
  assert.equal((await api('/runs/' + queued.id)).status, 'queued')
  console.log('PASS classic panel, cache hit, cancel/close, narrow viewport and paused queue protection')

  // Use the real import and controls. Only the device response is simulated.
  await page.setViewportSize({ width: 1280, height: 850 })
  await page.reload()
  await loadNative(
    page,
    opts.native
      .replace('precision = "fp32"', 'precision = "bf16"')
      .replace('device = "cpu"', 'device = "cuda"\ncompute_mode = "fast_int8"\nadaptive_cache = true'),
  )
  await page.locator('.block.runtime header strong').click()
  await button('本机测速', page.locator('.inspector')).click()
  const opt = dialog.getByRole('checkbox', { name: /自动调优/ })
  assert.equal(await opt.isChecked(), false)
  await opt.check()
  let submitted
  await page.route(
    '**/api/v1/tuning',
    async (route) => {
      submitted = route.request().postDataJSON()
      await route.fulfill({
        status: 202,
        json: {
          id: 'tuning',
          target: submitted.target,
          phase: 'complete',
          optimized: true,
          extra_candidates: 1,
          work: {
            bucket: [1024, 1024],
            batch: 1,
            accumulation: 1,
            requested_accumulation: 1,
            warmup: 2,
            measured: 5,
          },
          recommended: 'midpoint',
          original: { activation_cache_mib: -1 },
          results: [
            { id: 'current', it_per_sec: 1, changes: {}, peak_reserved_mib: 9000, prefetch: false },
            {
              id: 'midpoint',
              it_per_sec: 1.1,
              changes: { activation_cache_mib: 512 },
              peak_reserved_mib: 8000,
              peak_allocated_mib: 6300,
              activation_mib: 480,
              gates: 6,
              muon_compact_calls: 32,
              prefetch: true,
              execution: {
                op_int8_gemm_calls: 5024,
                op_int8_gemm_used: 3584,
                op_lora_backward_calls: 2048,
                op_lora_backward_used: 2016,
                op_lora_backward_mismatch: 32,
                op_muon_update_calls: 128,
                op_muon_update_used: 120,
                initial_prefetched_blocks: 19,
                initial_staging: 1,
                initial_prefetch_host_mib: 480,
                initial_cached_gates: 6,
                attention_probes_cudnn: 3,
              },
            },
          ],
        },
      })
    },
    { times: 1 },
  )
  await button('开始测速').click()
  await dialog.locator('.speed-diff').waitFor()
  assert.equal(submitted.optimize, true)
  assert.ok(submitted.flow.nodes.some((n) => n.params['runtime.adaptive_cache'] === true))
  assert.match(await dialog.innerText(), /追加实测 1 组/)
  assert.match(await dialog.innerText(), /Muon 小批量算子 32 次/)
  assert.match(await dialog.innerText(), /权重预取预计多占 480\.0 MiB 系统内存/)
  assert.match(await dialog.locator('.speed-diff').innerText(), /512/)
  assert.equal(await button('应用到草稿').isEnabled(), true)
  await page.screenshot({ path: 'local/auto-tuning.png' })
  const usage = dialog.locator('.operator-usage')
  assert.match(await usage.locator('summary').innerText(), /注意力 cuDNN/)
  await usage.locator('summary').click()
  assert.match(await usage.innerText(), /3584 \/ 5024/)
  assert.match(await usage.innerText(), /19 层（中转）/)
  assert.match(await usage.innerText(), /预取预计使用 480 MiB 系统内存/)
  assert.match(await usage.innerText(), /32 次因数值校验/)
  await usage.screenshot({ path: 'local/operator-usage.png' })
  await page.keyboard.press('Escape')
  assert.equal((await api('/runs')).total, 1)
  console.log('PASS opt-in tuning controls, CUDA fixture response, change preview and dismissal')
}, opts)
