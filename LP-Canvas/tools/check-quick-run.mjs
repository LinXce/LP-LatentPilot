import assert from 'node:assert/strict'
import { fixture, http, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'
import { newBlock } from '../src/flow/graph.ts'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const run = button('预检并运行')
  const check = button('预检')
  const dialog = page.locator('dialog.check')
  const close = async () => {
    await page.keyboard.press('Escape')
    await dialog.waitFor({ state: 'detached' })
  }
  const submissions = []
  const requests = []
  page.on('request', (req) => {
    if (req.method() !== 'POST') return
    if (req.url().endsWith('/checks')) requests.push(req.postDataJSON())
    if (req.url().endsWith('/runs')) submissions.push(req.postDataJSON())
  })

  // A normal invalid workflow must still show the actionable error.
  await run.click()
  await dialog.locator('.check-tag.failed').waitFor()
  await button('打开训练准备', dialog).waitFor()
  await close()
  assert.equal(submissions.length, 0)

  const base = (await api('/resources')).roots.find((r) => r.role === 'imports').ref
  const flow = await api('/workflows/import', { base, native: opts.native })
  flow.nodes.push(newBlock('train', 1050, 650, {}, 'unused'))
  await page.addInitScript(() => {
    window.chrome ??= {}
    window.chrome.webview = { postMessage() {}, addEventListener() {}, removeEventListener() {} }
  })
  await page.evaluate((w) => {
    localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w))
    window.sessionStorage.removeItem('lp.canvas.pending')
  }, flow)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  assert.equal(await page.locator('.choose-target').inputValue(), flow.target)
  for (const width of [1280, 961, 900, 750, 581, 500, 320]) {
    await page.setViewportSize({ width, height: 860 })
    const layout = await run.evaluate((b) => {
      const bar = b.closest('.topbar')
      const target = bar.querySelector('.choose-target')
      return {
        fits:
          bar.scrollWidth <= bar.clientWidth &&
          target.getBoundingClientRect().width >= (innerWidth >= 500 ? 96 : 52),
        adjacent: b.previousElementSibling.matches('.primary'),
        icon: b.firstElementChild.matches('svg') && b.firstElementChild.clientWidth > 0,
        text: b.querySelector('span').getBoundingClientRect().width > 0,
      }
    })
    assert.ok(layout.fits && layout.adjacent && layout.icon, 'desktop toolbar at ' + width)
    if (width >= 1200 || width <= 750) assert.equal(layout.text, width >= 1200)
  }
  await page.setViewportSize({ width: 1440, height: 900 })
  await api('/queue', { paused: true })

  // Supply terminal responses without fetching any model. A closed check may
  // finish after a new one starts, but must not arm the new one.
  let mode = 'cancel'
  const hold = Promise.withResolvers(),
    received = Promise.withResolvers()
  const routePattern = '**/api/v1/checks/*'
  await page.route(routePattern, async (route) => {
    const id = route.request().url().split('/').at(-1)
    const data = { id, scope: 'train', state: 'ready', target: flow.target }
    if (mode === 'cancel') {
      received.resolve(id)
      await hold.promise
    } else if (mode === 'ready') {
      const source = { NVFP4: 250, BF16: 2 }
      data.models = {
        files: {},
        origins: {},
        sizes: {},
        missing: [],
        offline: true,
        projections: { source, loaded: source, count: 252, quantized: 0, preserved: 250 },
      }
    } else if (mode === 'download') {
      Object.assign(data, {
        state: 'download',
        plan_pending: '模型补齐后才能核对基于 Token 的批次计划',
        models: {
          files: {},
          origins: {},
          missing: ['missing.bin'],
          sizes: { 'missing.bin': 42 },
          remaining_bytes: 42,
          download_bytes: 42,
          repo: 'fixture',
          revision: 'local',
        },
      })
    } else if (mode === 'blocked') Object.assign(data, { state: 'blocked', reason: '不可运行' })
    else if (mode === 'expired') data.expires = 1
    else if (mode === 'wrong-target') data.target = 'unused'
    else if (mode === 'wrong-id') data.id = 'wrong'
    else if (mode === 'unexpected') data.state = 'unknown'
    await route.fulfill({ json: data })
  })
  try {
    // The second physical click lands on the newly opened modal's backdrop.
    await run.dblclick()
    await button('取消运行', dialog).waitFor()
    const cancelId = await received.promise
    const cancel = page.waitForResponse('**/api/v1/checks/' + cancelId + '/cancel')
    await button('取消运行', dialog).click()
    await dialog.waitFor({ state: 'detached' })
    assert.ok((await cancel).ok())
    mode = 'ready'
    await check.click()
    await dialog.locator('.check-tag.ready').waitFor()
  } finally {
    hold.resolve()
  }
  await button('排队运行 训练 1', dialog).waitFor()
  const packed = dialog.locator('[aria-label="底模投影精度"]')
  assert.match(await packed.innerText(), /四位权重按投影解码，可选 BF16 加速/)
  await page.setViewportSize({ width: 375, height: 800 })
  assert.ok(await packed.evaluate((el) => el.scrollWidth <= el.clientWidth))
  await page.setViewportSize({ width: 1440, height: 900 })
  await close()
  for (mode of ['wrong-target', 'wrong-id', 'unexpected']) {
    await check.click()
    await dialog.locator('.check-tag.failed').waitFor()
    assert.equal(await button('排队运行 训练 1', dialog).count(), 0)
    await close()
  }
  for (mode of ['download', 'blocked', 'expired', 'wrong-target']) {
    await run.click()
    if (mode === 'expired') await button('重新预检', dialog).waitFor()
    else await dialog.locator('.check-tag.' + (mode === 'wrong-target' ? 'failed' : mode)).waitFor()
    if (mode === 'download') {
      await dialog.getByText('模型补齐后才能核对基于 Token 的批次计划').waitFor()
      assert.ok(await button('排队补齐并训练', dialog).isDisabled())
      assert.ok(!(await dialog.locator('input[type=checkbox]').isChecked()))
    }
    await close()
  }
  await page.unroute(routePattern)
  assert.equal(submissions.length, 0)
  assert.equal((await api('/runs')).total, 0)
  // A real preflight shows what will enter the model on the chosen branch.
  await check.click()
  await dialog.locator('.check-tag.ready').waitFor({ timeout: 60000 })
  const projection = dialog.locator('[aria-label="底模投影精度"]')
  await projection.waitFor()
  assert.match(await projection.textContent(), /底模文件\s*FP32\s*加载后\s*FP32\s*未启用量化/)
  await page.setViewportSize({ width: 480, height: 800 })
  assert.ok(await projection.evaluate((el) => el.scrollWidth <= el.clientWidth))
  await page.setViewportSize({ width: 1440, height: 900 })
  await close()
  assert.equal(submissions.length, 0)
  console.log('PASS preflight source and effective projection precision')
  // The create response can arrive after the dialog was dismissed.
  const receipt = Promise.withResolvers()
  const release = Promise.withResolvers()
  const create = '**/api/v1/checks'
  await page.route(create, async (route) => {
    const response = await route.fetch()
    receipt.resolve((await response.json()).id)
    await release.promise
    await route.fulfill({ response })
  })
  await check.click()
  const lateId = await receipt.promise
  const canceled = page.waitForResponse('**/api/v1/checks/' + lateId + '/cancel')
  await button('取消检查', dialog).click()
  release.resolve()
  assert.ok((await canceled).ok())
  await page.unroute(create)
  assert.equal(submissions.length, 0)
  console.log(
    'PASS failed, canceled, late, manual, download, blocked, expired and mismatched checks do not submit',
  )

  // A real check must use the latest edit, the selected branch and the very
  // same snapshot in the queue. A second click must not duplicate either POST.
  const total = requests.length
  const openInspector = page.getByTitle('打开参数', { exact: true })
  if (await openInspector.isVisible()) await openInspector.click()
  const amount = page.locator('[id="in-training.max_steps"]')
  await amount.fill('3')
  await run.evaluate((b) => {
    b.focus()
    b.click()
    b.click()
  })
  await page.locator('[data-status=queued]').waitFor({ timeout: 60000 })
  assert.equal(requests.length, total + 1)
  assert.equal(submissions.length, 1)
  const request = submissions[0]
  assert.equal(request.allow_download, false)
  assert.equal(request.target, flow.target)
  assert.deepEqual(request.flow, requests.at(-1).flow)
  const report = await api('/checks/' + request.check_id)
  assert.equal(report.state, 'ready')
  assert.equal(report.plan.total_steps, 3)
  const id = await page.locator('.run-body').getAttribute('data-current')
  const saved = await api('/runs/' + id + '/snapshot')
  assert.deepEqual(saved.flow, request.flow)
  assert.equal(saved.config.training.max_steps, 3)
  assert.equal(saved.config.runtime.device, 'cpu')
  assert.equal((await api('/runs')).total, 1)
  assert.deepEqual(await api('/checks/' + request.check_id + '/cancel', {}), { canceled: false })
  assert.equal((await api('/checks/' + request.check_id)).state, 'ready')
  if (process.env.LP_CHECK_PAUSED_ONLY === '1') {
    assert.equal((await api('/runs/' + id)).status, 'queued')
    console.log('PASS one checked snapshot, no duplicate submission, queue remains paused')
    return
  }
  await api('/queue', { paused: false })
  const row = await waitUntil(async () => {
    const r = await api('/runs/' + id)
    return ['succeeded', 'failed', 'canceled'].includes(r.status) && r
  })
  assert.equal(row.status, 'succeeded', row.error)
  assert.equal(row.progress.step, 3)
  assert.equal((await api('/runs')).total, 1)
  console.log('PASS one preflight, one queued snapshot, manual queue resume and tiny CPU training')
}, opts)
