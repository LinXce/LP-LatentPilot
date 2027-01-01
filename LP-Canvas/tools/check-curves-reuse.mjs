// Synthetic events on a frozen tiny CPU preflight. The only queue is paused
// before the local service starts. This test never launches a training worker.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, loadNative, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
const python = (code, ...args) =>
  execFileSync(
    process.env.LP_PYTHON,
    [
      '-I',
      '-B',
      '-X',
      'utf8',
      '-c',
      'from pathlib import Path\nfrom lp_service.store import Store,append,status,dump\nimport sys\nstore=Store(Path(sys.argv[1]))\n' +
        code,
      opts.home,
      ...args,
    ],
    { encoding: 'utf8', windowsHide: true },
  )
python('store.pause(True)')
const depth = JSON.parse(
  await readFile(resolve(process.env.LP_FIXTURE, 'model/transformer/config.json'), 'utf8'),
).num_layers
const blocks = Array.from({ length: depth === 42 ? 32 : 1 }, (_, i) => i + (depth === 42 ? 10 : 0))
const source = opts.native
  .replace('rank = 4', 'rank = 32')
  .replace('alpha = 4', 'alpha = 128\nblocks = ' + JSON.stringify(blocks))
  .replace(
    'max_steps = 4',
    'max_steps = 1200\noptimizer = "muon"\nlearning_rate = 0.0003\nschedule = "cosine"\nwarmup_ratio = 0.05',
  )
  .replace('name = "same"', 'name = "History"')
const seed = String.raw`
key=sys.argv[2]
with store.connection(True) as db:
    assert store.paused(db)
    append(db,key,"sample",dict(step=0,index=0))
    for i in range(1,1201):
        row=dict(step=i,epoch=(i+1)//2,total_steps=1200,total_epochs=600,loss=.12+1/i+(i%20)*.001,
          lr=.0003,grad_norm=.3,it_per_sec=1.9+(i%17)*.01,images_per_sec=3.8,eta_seconds=0,
          allocated_mib=5080+i%16,reserved_mib=6100 if i<536 else 5900)
        if i==800: row["validation_loss"]=.125
        append(db,key,"progress",row)
        if i in [111,310,900,907,1200]:
            append(db,key,"checkpoint",dict(step=i,purpose="scheduled"))
            append(db,key,"export",dict(step=i,ema=False))
        if i==111:
            append(db,key,"export",dict(step=i,ema=True))
            for idx in range(3): append(db,key,"sample",dict(step=i,index=idx))
        if i==536:
            append(db,key,"activation_policy",dict(step=i,message="动态激活缓存切换到缩减档"))
        if i==670:
            append(db,key,"live",dict(live=dict(step=i,pending=""),message="已暂停"))
    db.execute('UPDATE runs SET progress=? WHERE id=?',(dump(row),key))
    status(db,key,"succeeded",result=dict(metrics=dict(updated=1200,update_seconds=618,peak_allocated_mib=5400),
       exports=[],checkpoints=[],samples=[],issues=[],warnings=[]))
`
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  assert.equal((await api('/runs')).paused, true)
  const task = await api('/runs', await work(source))
  assert.equal(task.status, 'queued')
  python(seed, task.id)
  const original = await api('/runs/' + task.id + '/snapshot')
  const sparse = (await api('/runs/' + task.id + '/events?markers=true&limit=1000')).events
  assert.equal(sparse.length, 18)
  assert.ok(!JSON.stringify(sparse).includes('path'))
  assert.equal(sparse[0].step, 0)
  const btn = (name, scope = page) => scope.getByRole('button', { name, exact: true })
  const shot = async (name) => {
    if (process.env.LP_LIGHT_TEST)
      await page.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, name + '.png') })
  }
  const theme = async (design, theme) => {
    await page.evaluate(
      ({ design, theme }) => {
        for (const [name, value] of Object.entries({ design, theme }))
          window.dispatchEvent(new StorageEvent('storage', { key: 'lp.canvas.' + name, newValue: value }))
      },
      { design, theme },
    )
    await page.locator('html[data-theme="' + theme + '"][data-design="' + design + '"]').waitFor()
  }
  const panel = page.locator('.run-panel'),
    body = panel.locator('.run-body')
  const tab = (title) => btn(title, panel.locator('.run-head'))
  const draft = () => page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  const widths = (s) =>
    page.evaluate(
      (selector) =>
        [...document.querySelectorAll(selector)]
          .filter((el) => el.clientWidth && el.scrollWidth > el.clientWidth + 2)
          .map((el) => [el.className, el.clientWidth, el.scrollWidth]),
      s,
    )
  const submissions = []
  page.on('request', (req) => {
    if (req.method() === 'POST' && /\/runs($|\/batch$|\/\w+\/live$)/.test(req.url()))
      submissions.push(req.url())
  })
  await loadNative(
    page,
    opts.native.replace('[training]', '[training]\noptimizer = "adamw"\nwarmup_steps = 1'),
  )
  await page.locator('.panel-toggle').click()
  await btn('展开监视器').click()
  await btn('历史', panel.locator('.queue-filters')).click()
  await panel.locator('[data-run="' + task.id + '"]').click()
  await body.locator('.event-track [data-step="111"]').waitFor()
  const before = await draft()
  const marker = body.locator('.event-track [data-step="111"]')
  await marker.hover()
  await body.locator('.near-events').filter({ hasText: 'EMA 权重' }).waitFor()
  assert.match(await body.locator('.near-events').innerText(), /采样 3 张/)
  await shot('curve-events')
  await marker.click()
  const pick = body.locator('.event-detail')
  await pick.getByText(/EMA 权重/).click()
  await body.locator('.log-line.is-focus[data-event="export"]').waitFor()
  assert.equal(
    Number(await body.locator('.log-line.is-focus small').innerText()),
    sparse.find((e) => e.ema).seq,
  )
  await body.locator('.log-line.is-focus .chart-link').click()
  await pick.getByText(/第 111 步/).waitFor()
  await btn('下一个事件步', pick).click()
  assert.match(await pick.innerText(), /第 310 步/)
  await btn('取消事件定位', pick).click()
  await body.locator('.event-track [aria-label^="放大第"]').first().click()
  await body.locator('.event-track [data-step="907"]').waitFor()
  await btn('显示全部记录', body).click()
  const filters = body.getByRole('group', { name: '曲线事件筛选' })
  await btn('显存调度', filters).click()
  assert.equal(await body.locator('.event-track [data-step="536"]').count(), 0)
  await btn('显存调度', filters).click()
  await body.locator('.event-track [data-step="536"]').click()
  await pick.getByText(/缩减档/).waitFor()
  const metric = body.getByLabel('曲线指标', { exact: true })
  await metric.click()
  await page.getByRole('option', { name: '已保留显存（MiB）' }).click()
  await body.locator('svg[aria-label="已保留显存（MiB）"]').waitFor()
  assert.match(await pick.innerText(), /缩减档/)
  await shot('curve-memory')
  await theme('minimal', 'dark')
  await page.setViewportSize({ width: 960, height: 680 })
  await shot('curve-dark')
  assert.deepEqual(await widths('.curve-options,.event-detail,.progress-metrics,.filters'), [])
  await page.setViewportSize({ width: 1440, height: 900 })
  await theme('classic', 'light')
  await tab('对比').click()
  await btn('复用 A 参数', body).click()
  await body.locator('.reuse').waitFor()
  await btn('收起复用面板', body).click()
  await tab('快照').click()
  await btn('复用部分参数', body).click()
  const choices = body.locator('.reuse')
  const apply = btn('应用到当前工作流', choices)
  await apply.waitFor()
  assert.equal(await apply.isDisabled(), true)
  for (const name of ['训练层与投影', 'Rank 与 Alpha', '优化器', '学习率与预热'])
    await choices.getByRole('checkbox', { name, exact: true }).check()
  await shot('reuse-preview')
  assert.equal(await apply.isEnabled(), true, await choices.innerText())
  assert.match(await choices.locator('[data-field="lora.alpha"]').innerText(), /128/)
  assert.deepEqual((await draft()).nodes, before.nodes)
  await page.setViewportSize({ width: 1000, height: 720 })
  await theme('minimal', 'dark')
  await shot('reuse-narrow')
  assert.deepEqual(await widths('.reuse,.preview,.reuse-content,.reuse table,.reuse-head'), [])
  await page.setViewportSize({ width: 1440, height: 900 })
  await theme('classic', 'light')
  await apply.click()
  await choices.waitFor({ state: 'hidden' })
  const after = await waitUntil(async () => {
    const w = await draft()
    return w?.revision > before.revision && w
  }, 3000)
  assert.equal(after.revision, before.revision + 1)
  for (const n of before.nodes.filter((n) => !['adapter', 'optimizer'].includes(n.kind)))
    assert.deepEqual(
      after.nodes.find((x) => x.id === n.id),
      n,
    )
  assert.deepEqual(submissions, [])
  await btn('收起监视器').click()
  const response = page.waitForResponse(
    (r) => r.url().endsWith('/api/v1/checks') && r.request().method() === 'POST',
  )
  await page.locator('.topbar .primary').first().click()
  const check = page.locator('dialog.check')
  await check.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 30000 })
  assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
  const sent = await response
  assert.ok(
    sent
      .request()
      .postDataJSON()
      .flow.nodes.every((n) => !n.inactive && !n.drafts),
  )
  const { id } = await sent.json()
  const result = await waitUntil(async () => {
    const x = await api('/checks/' + id)
    return x.state !== 'checking' && x
  })
  assert.equal(result.state, 'ready', JSON.stringify(result.error))
  assert.equal(result.effective.training.optimizer, 'muon')
  assert.equal(result.effective.training.warmup_ratio, 0.05)
  assert.equal(result.effective.training.warmup_steps, 0)
  assert.equal(result.effective.training.learning_rate, 0.0003)
  assert.deepEqual(result.effective.lora.blocks, blocks)
  assert.equal(result.effective.lora.rank, 32)
  assert.equal(result.effective.lora.alpha, 128)
  assert.equal(result.effective.training.max_steps, 4)
  assert.equal(result.effective.output.name, 'same')
  assert.deepEqual(await api('/runs/' + task.id + '/snapshot'), original)
  await page.keyboard.press('Escape')
  await check.waitFor({ state: 'hidden' })
  await page.keyboard.press('Control+z')
  await waitUntil(async () => (await draft()).revision > after.revision, 3000)
  const undone = await draft()
  assert.deepEqual(undone.nodes, before.nodes)
  assert.deepEqual(undone.edges, before.edges)
  assert.deepEqual(submissions, [])
  assert.equal((await api('/runs')).paused, true)
  console.log(
    'PASS event overlay, log round-trip, zoom, filters, history & comparison reuse, preflight and single undo',
  )
}, opts)
