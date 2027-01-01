import { withPage } from './with-engine.mjs'
import { fixture, http, waitUntil, submitNative } from './flows.mjs'
import assert from 'node:assert/strict'
import { dirname, resolve } from 'node:path'
import { stat, readFile, rename } from 'node:fs/promises'
import { createHash } from 'node:crypto'
const opts = await fixture()
console.log('trial', opts.home)
const conf =
  opts.native.replaceAll('\r\n', '\n').replace('seed = 42', 'seed = 42\nema_window = 0.4') +
  '\n[sample]\nnegative_prompt="red"\nwidth=64\nheight=64\nsteps=2\nskip_layer=-1\nat_end=false\n'
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const button = (name, ctx = page) => ctx.getByRole('button', { name, exact: true })
  const picker = page.locator('.trial-picker')
  const sampling = button('生图采样', page.locator('.nav-rail'))
  const allTasks = async () => {
    await sampling.click()
    await button('切换任务', task).click()
  }
  const onTask = button('权重对比 · 当前任务', page.locator('.run-head'))
  const task = page.getByRole('region', { name: '采样任务', exact: true })
  const single = page.getByRole('tab', { name: '单图采样' })
  const compare = page.getByRole('tab', { name: '权重对比' })
  await sampling.click()
  await button('前往模型管理添加底模').waitFor()
  assert.equal(await picker.count(), 0)
  await button('训练记录').click()
  await picker.getByText('还没有可采样的训练任务').waitFor()
  assert.equal(await single.getAttribute('aria-selected'), 'true')
  assert.equal(await sampling.getAttribute('aria-current'), 'page')
  assert.equal(await page.locator('dialog[open]').count(), 0)
  await button('返回画布').click()
  await submitNative(page, conf)
  const row = page.locator('.run-body[data-status=succeeded]')
  await row.waitFor({ timeout: 90000 })
  const id = await row.getAttribute('data-current')
  const run = '/runs/' + id,
    base = run + '/trials'
  const files = await api(run + '/artifacts')
  const before = await api(run + '/snapshot')
  const original = await api(run)
  assert.equal(files.samples.length, 0)
  assert.deepEqual(await api(base), [])
  const output = async () =>
    Promise.all(
      files.exports.map((f) => stat(resolve(original.directory, f.path)).then((s) => [s.mtimeMs, s.size])),
    )
  const proof = await output()
  const picked = await api('/runs?limit=50&sampling=true')
  assert.equal(picked.total, 1)
  assert.deepEqual(Object.keys(picked.runs[0]).sort(), [
    'adapter',
    'base_model',
    'created',
    'directory',
    'id',
    'name',
    'output_available',
    'status',
  ])
  assert.equal(picked.runs[0].id, id)
  const compact = await api(run + '/sampling')
  assert.deepEqual(compact.exports, files.exports)
  assert.equal(compact.base, true)
  assert.deepEqual(Object.keys(compact).sort(), ['base', 'exports', 'recent', 'sample'])
  assert.equal(compact.sample.steps, 2)
  assert.equal(compact.sample.every_steps, undefined)
  assert.equal(await page.locator('.run-head .tabs .selected').innerText(), '指标')
  await onTask.click()
  await task.waitFor()
  assert.equal(await compare.getAttribute('aria-selected'), 'true')
  assert.equal(await page.locator('dialog[open],.run-panel').count(), 0)
  await task.locator('.weight-choices input').first().waitFor()
  assert.equal(await task.locator('.weight-choices input:checked').count(), 1)
  await task.getByLabel('对比提示词 1').fill('blue')
  await task.getByLabel('包含底模对照').uncheck()
  await button('滑块三档', task).click()
  assert.equal(await task.getByLabel('权重强度').inputValue(), '-1, 1')
  assert.ok(await task.getByLabel('包含底模对照').isChecked())
  assert.deepEqual(await api(base), [])
  await task.locator('.weight-choices label').filter({ hasText: '第 4 步 · EMA' }).click()
  await task.getByLabel('权重强度').fill('1, 0.6')
  await page.screenshot({ path: 'local/trial-form.png' })
  await button('核对出图数量').click()
  await button('确认生成 5 张').waitFor()
  assert.ok(await page.getByRole('region', { name: '核对采样参数' }).isVisible())
  assert.equal(await page.locator('dialog[open]').count(), 0)
  assert.deepEqual(await api(base), [])
  await button('返回修改').click()
  await button('核对出图数量').click()
  await button('确认生成 5 张').click()
  const current = await waitUntil(async () => (await api(base))[0])
  const report = await waitUntil(async () => {
    const r = await api(base + '/' + current.id)
    if (r.phase === 'failed') throw Error(r.error)
    return r.phase === 'complete' && r
  })
  assert.equal(report.images.length, 5)
  assert.ok(report.images.every((i) => i.seed === 42))
  await task.locator('article').nth(4).waitFor()
  await page.waitForFunction(() =>
    [...document.querySelectorAll('.trial-grid article img')].every(
      (el) => el.complete && el.naturalWidth === 64,
    ),
  )
  // Keep the original image and favorite ids even though strengths are sorted in the UI.
  const table = task.locator('.trial-matrix')
  const indices = () =>
    task
      .locator('.trial-grid article img')
      .evaluateAll((images) => images.map((img) => Number(img.src.split('/').at(-1))))
  assert.equal(await task.locator('.reference img').getAttribute('alt'), '底模对照')
  assert.deepEqual(
    await table
      .locator('thead [data-strength]')
      .evaluateAll((headers) => headers.map((e) => Number(e.dataset.strength))),
    [0.6, 1],
  )
  assert.deepEqual(
    await table.locator('tbody tr').evaluateAll((rows) => rows.map((e) => e.dataset.asset)),
    report.plan.assets,
  )
  assert.deepEqual(await indices(), [0, 2, 1, 4, 3])
  const aligned = async () => {
    const cells = await table.locator('td').evaluateAll((items) =>
      items.map((e) => {
        const { x, y } = e.getBoundingClientRect()
        return [x, y]
      }),
    )
    const [[x, y], [x2], [, y2]] = cells
    assert.ok(x2 > x && y2 > y)
    assert.deepEqual(cells, [
      [x, y],
      [x2, y],
      [x, y2],
      [x2, y2],
    ])
  }
  await aligned()
  const originalSize = page.viewportSize()
  await page.setViewportSize({ width: 640, height: 720 })
  await aligned()
  await page.setViewportSize({ width: 340, height: 558 })
  const pane = task.locator('.matrix-scroll')
  const pinned = () =>
    pane.evaluate((el) => {
      const header = el.querySelector('thead th[data-strength]').getBoundingClientRect()
      const label = el.querySelector('tbody th').getBoundingClientRect()
      return [header.top, label.left]
    })
  const fixed = await pinned()
  const offsets = await pane.evaluate((el) => {
    el.scrollTo({ left: el.scrollWidth, top: el.scrollHeight, behavior: 'instant' })
    return [el.scrollLeft, el.scrollTop]
  })
  assert.ok(
    offsets.every((offset) => offset > 0),
    JSON.stringify(offsets),
  )
  assert.deepEqual(await pinned(), fixed)
  await page.setViewportSize(originalSize)
  await task.locator('.preview').nth(1).click()
  const zoom = page.locator('dialog.trial-zoom')
  await zoom.getByLabel('右侧对比权重').selectOption('0')
  const split = zoom.getByLabel('对比位置')
  await split.focus()
  await split.press('ArrowRight')
  assert.equal(await split.inputValue(), '51')
  await button('并排对比', zoom).click()
  assert.equal(await zoom.locator('.comparison.side img').count(), 2)
  await button('关闭对话框', zoom).click()
  await task.locator('[title="标记此图"]').nth(1).click()
  await button('已标记 1').waitFor()
  assert.deepEqual((await api(base + '/' + current.id)).favorites, [2])
  const checkSelected = async (name) => {
    const choice = button(name, task)
    assert.equal(await choice.getAttribute('aria-pressed'), 'true')
    const ratio = await choice.evaluate((el) => {
      const luminance = (rgb) => {
        const channels = rgb
          .match(/\d+/g)
          .slice(0, 3)
          .map((v) => Number(v) / 255)
        const [r, g, b] = channels.map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
      }
      const style = getComputedStyle(el)
      const fg = luminance(style.color)
      const bg = luminance(style.backgroundColor)
      return (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05)
    })
    assert.ok(ratio >= 4.5, name + ' contrast ' + ratio)
  }
  // The theme can change from another window while the matrix stays open.
  const switchTheme = async (mode) => {
    await page.evaluate((newValue) => {
      window.dispatchEvent(new StorageEvent('storage', { key: 'lp.canvas.theme', newValue }))
    }, mode)
    await page.locator('html[data-theme="' + mode + '"]').waitFor()
  }
  await checkSelected('提示词 1')
  await page.screenshot({ path: 'local/trial-results.png' })
  await switchTheme('dark')
  await checkSelected('提示词 1')
  await page.screenshot({ path: 'local/trial-results-dark.png' })
  await button('已标记 1').click()
  await checkSelected('已标记 1')
  await switchTheme('light')
  await checkSelected('已标记 1')
  assert.equal(await task.locator('article').count(), 1)
  assert.deepEqual(await indices(), [2])
  await button('复制到 ComfyUI').click()
  const transfer = page.locator('dialog.copy-weight')
  assert.ok(await button('确认复制', transfer).isDisabled())
  await button('选择权重目标目录', transfer).click()
  await page.locator('dialog.paths .use-root').first().click()
  await transfer.getByLabel('文件名').fill('试用确认')
  await button('确认复制', transfer).click()
  await transfer.getByText(/文件摘要一致/).waitFor()
  const source = files.exports.find((x) => x.id === report.variants[report.images[2].slot].asset)
  const verifyTransfer = async () =>
    assert.equal(
      createHash('sha256')
        .update(await readFile(resolve(opts.home, 'output', '试用确认.safetensors')))
        .digest('hex'),
      source.sha256,
    )
  await verifyTransfer()
  await button('完成', transfer).click()
  const destination = (await api('/resources')).roots.find((r) => r.role === 'output').ref
  const send = { name: '试用确认', destination, asset: source.id, sha256: source.sha256 }
  await api(run + '/copy-weight', send, 409)
  await api(run + '/copy-weight', { ...send, name: '../escape' }, 422)
  await api(run + '/copy-weight', { ...send, name: '替换', sha256: 'changed' }, 409)
  await verifyTransfer()
  await button('返回训练队列').click()
  await allTasks()
  const item = picker.locator('[data-trial-run="' + id + '"]')
  await item.waitFor()
  await page.setViewportSize({ width: 375, height: 660 })
  const details = await item.locator('small').boundingBox()
  const timestamp = await item.locator('time').boundingBox()
  assert.ok(details.y + details.height <= timestamp.y, 'The run ID and date must not overlap')
  await page.setViewportSize(originalSize)
  const search = picker.getByLabel('搜索已加载的采样任务')
  await page.keyboard.press('Control+f')
  assert.ok(await search.evaluate((el) => el === document.activeElement))
  await search.fill('no-match')
  assert.equal(await item.count(), 0)
  await search.press('Escape')
  assert.equal(await search.inputValue(), '')
  await item.waitFor()
  await search.fill(id.slice(0, 7))
  await search.press('ArrowDown')
  assert.ok(await item.evaluate((el) => el === document.activeElement))
  await page.keyboard.press('Enter')
  await button('已标记 1').waitFor()
  await button('切换任务', task).click()
  await item.waitFor()
  assert.equal(await search.inputValue(), id.slice(0, 7))
  await button('返回训练队列').click()
  await page.setViewportSize({ width: 375, height: 660 })
  assert.equal(await onTask.innerText(), '权重对比')
  await page.setViewportSize(originalSize)
  assert.equal((await api(base)).length, 1)
  assert.equal((await api('/runs')).total, 1)
  assert.deepEqual(await api(run + '/snapshot'), before)
  assert.deepEqual(proof, await output())
  const quote = await api(base + '/preview', report.plan)
  await api(base, { plan: { ...report.plan, strengths: [0.3] }, confirm: quote.confirm }, 409)
  await api(base + '/preview', { ...report.plan, assets: ['unverified'] }, 422)
  const job = await api(base, { plan: report.plan, confirm: quote.confirm })
  await api(base + '/' + job.id + '/cancel', {})
  await waitUntil(async () => (await api(base + '/' + job.id)).phase === 'canceled')
  await button('产物').click()
  await onTask.click()
  await task.getByLabel('生成记录').selectOption(current.id)
  await button('已标记 1', task).waitFor()
  assert.deepEqual(await indices(), [0, 2, 1, 4, 3])
  await button('返回训练队列').click()
  const other = await api(
    '/runs',
    await work(
      conf.replace(
        '[lora]\nrank = 4\nalpha = 4',
        '[components]\nadapter = "lokr"\n[lokr]\nrank=2\nalpha=4\nfactor=4',
      ),
    ),
  )
  await api(base, { plan: report.plan, confirm: quote.confirm }, 409)
  const lokr = await waitUntil(async () => {
    const r = await api('/runs/' + other.id)
    if (r.status === 'failed') throw Error(r.error)
    return r.status === 'succeeded' && r
  })
  assert.equal(lokr.adapter, 'lokr')
  const lb = '/runs/' + other.id + '/trials'
  const plan = {
    ...report.plan,
    assets: [lokr.result.exports.at(-1).id],
    sample: {
      ...report.plan.sample,
      prompts: [...report.plan.sample.prompts, { prompt: 'orange', width: 80, height: 64 }],
    },
  }
  const q = await api(lb + '/preview', plan)
  const t = await api(lb, { plan, confirm: q.confirm })
  const result = await waitUntil(async () => {
    const r = await api(lb + '/' + t.id)
    if (r.phase === 'failed') throw Error(r.error)
    return r.phase === 'complete' && r
  })
  assert.equal(result.images.length, 6)
  assert.deepEqual(
    result.images.map((i) => i.seed),
    [42, 43, 42, 43, 42, 43],
  )
  assert.equal(result.images[1].width, 80)
  await page.locator('[title="刷新任务"]').click()
  await page.locator('[data-run="' + other.id + '"]').click()
  await button('样图').click()
  await onTask.click()
  await button('提示词 2', task).click()
  await table.locator('td .preview').last().waitFor()
  assert.deepEqual(await indices(), [1, 5, 3])
  assert.equal(await table.locator('tbody tr').count(), 1)
  assert.match(await task.locator('.conditions').innerText(), /80 × 64/)
  const reference = await task.locator('.reference img').boundingBox()
  const cell = await table.locator('td img').first().boundingBox()
  for (const key of ['y', 'width', 'height']) assert.ok(Math.abs(reference[key] - cell[key]) <= 1)
  assert.equal((await api(lb)).length, 1)
  await button('返回训练队列').click()
  // Cancellation before the output directory exists leaves no saved comparison.
  // A completed matrix must reopen in either case, without modifying history.
  const history = await api(base)
  assert.ok(history.some((r) => r.id === current.id))
  await allTasks()
  await item.click()
  if (history.length > 1) await task.getByLabel('生成记录').selectOption(current.id)
  await button('已标记 1', task).waitFor()
  assert.deepEqual(await indices(), [0, 2, 1, 4, 3])
  await button('返回训练队列').click()
  assert.equal(await row.getAttribute('data-current'), other.id)
  assert.equal(await page.locator('.run-head .tabs .selected').innerText(), '样图')
  assert.deepEqual(await api(base), history)
  // Reuse the plan in single mode without replaying its extra variants or saved prompt rows.
  await sampling.click()
  await button('新建对比', task).click()
  await button('添加提示词', task).click()
  await task.getByLabel('对比提示词 2').fill('hidden second prompt')
  await single.click()
  await task.getByLabel('正向提示词').fill('green')
  await task.getByLabel('采样权重').selectOption('')
  await task.getByLabel('种子', { exact: true }).fill('123')
  await page.keyboard.press('Control+,')
  await page.locator('.settings-page').waitFor()
  assert.equal(await page.locator('.sampling-page,.trial-grid,dialog[open]').count(), 0)
  await button('返回生图采样').click()
  assert.equal(await task.getByLabel('正向提示词').inputValue(), 'green')
  assert.equal(await task.getByLabel('采样权重').inputValue(), '')
  await compare.click()
  assert.equal(await task.getByLabel('对比提示词 2').inputValue(), 'hidden second prompt')
  await single.click()
  const previewRequest = page.waitForRequest((r) => r.url().endsWith(base + '/preview'))
  await button('核对出图数量', task).click()
  const request = (await previewRequest).postDataJSON()
  assert.deepEqual([request.assets, request.strengths, request.baseline], [[], [], true])
  assert.deepEqual(request.sample.prompts, [{ prompt: 'green', width: 64, height: 64 }])
  assert.equal(request.sample.seed, 123)
  const generate = button('确认生成 1 张', task)
  await generate.waitFor()
  assert.deepEqual(await api(base), history)
  const never = []
  const watch = (r) => {
    if (r.url().includes(base + '\/') && r.url().includes('progress=true')) never.push(r.url())
  }
  const startReply = page.waitForResponse((r) => r.url().endsWith(base) && r.request().method() === 'POST')
  await generate.click()
  const baseJob = await (await startReply).json()
  assert.equal(baseJob.count, 1)
  await button('后台继续').click()
  await row.waitFor()
  page.on('request', watch)
  const done = async (id) =>
    waitUntil(async () => {
      const report = await api(base + '/' + id)
      if (report.phase === 'failed') throw Error(report.error)
      return report.phase === 'complete' && report
    })
  const one = await done(baseJob.id)
  page.off('request', watch)
  assert.deepEqual(never, [], 'Inactive sampling must not poll progress')
  assert.equal(one.images[0].seed, 123)
  assert.deepEqual(one.variants, [{ asset: '', strength: 0 }])
  await sampling.click()
  const picture = task.locator('.one-sample img')
  await picture.waitFor()
  assert.equal(await picture.getAttribute('alt'), '底模对照')
  await button('继续采样').click()
  await compare.click()
  assert.equal(await task.getByLabel('对比提示词 2').inputValue(), 'hidden second prompt')
  assert.equal(await task.locator('.weight-choices input:checked').count(), 2)
  assert.equal(await task.getByLabel('权重强度').inputValue(), '1, 0.6')
  await single.click()
  const pick = files.exports.find((f) => !f.ema && f.step === 4)
  await task.getByLabel('采样权重').selectOption(pick.id)
  await task.getByLabel('权重强度').fill('0.7')
  await button('核对出图数量').click()
  const weightReply = page.waitForResponse((r) => r.url().endsWith(base) && r.request().method() === 'POST')
  await generate.click()
  const withWeight = await done((await (await weightReply).json()).id)
  assert.deepEqual(withWeight.variants, [{ asset: pick.id, strength: 0.7 }])
  assert.equal(withWeight.images.length, 1)
  assert.equal(withWeight.images[0].seed, 123)
  await picture.waitFor({ timeout: 10000 })
  assert.match(await picture.getAttribute('alt'), /第 4 步 · 普通 × 0.7/)
  await page.screenshot({ path: 'local/trial-single.png' })
  await task.getByLabel('生成记录').selectOption(current.id)
  await button('已标记 1', task).waitFor()
  assert.equal(await compare.getAttribute('aria-selected'), 'true')
  assert.deepEqual(await indices(), [0, 2, 1, 4, 3])
  await button('返回训练队列').click()
  assert.deepEqual(await api(run + '/snapshot'), before)
  assert.deepEqual(await output(), proof)
  assert.equal((await api('/runs')).total, 2)
  // A recent single result must not replace the queue's comparison shortcut.
  await page.locator('[data-run="' + id + '"]').click()
  await page.locator('.run-body[data-current="' + id + '"]').waitFor()
  await onTask.click()
  await task.locator('.weight-choices').waitFor()
  assert.equal(await compare.getAttribute('aria-selected'), 'true')
  await page.keyboard.press('Escape')
  // A service restart can remove an in-flight job before it has written a report.
  const currentInputs = await api(run + '/sampling')
  const infoUrl = '**/api/v1' + run + '/sampling'
  const sampleUrl = '**/api/v1' + base + '/' + withWeight.id
  let polls = 0
  await page.route(infoUrl, (r) => r.fulfill({ json: { ...currentInputs, active: withWeight.id } }))
  await page.route(sampleUrl, (r) =>
    r.fulfill({
      json: { ...withWeight, phase: 'verifying', model_bytes: 128, model_total: 512, images: [] },
    }),
  )
  await page.route(sampleUrl + '?progress=true', (r) => {
    polls++
    if (polls === 1)
      return r.fulfill({
        json: { run: id, id: withWeight.id, phase: 'drawing', iteration: 1, iterations: 2, images: [] },
      })
    return r.fulfill({ status: 404, json: { error: { message: '测试生成记录不存在' } } })
  })
  await sampling.click()
  await task.locator('.phase').filter({ hasText: '25%' }).waitFor()
  await task.locator('.phase').filter({ hasText: '1 / 2 步' }).waitFor()
  assert.doesNotMatch(await task.locator('.phase').innerText(), /25%/)
  await task.getByText('测试生成记录不存在', { exact: false }).first().waitFor()
  assert.ok(await button('切换任务').isEnabled())
  await page.waitForTimeout(1150)
  assert.equal(polls, 2)
  await page.keyboard.press('Escape')
  await page.unroute(infoUrl)
  await page.unroute(sampleUrl)
  await page.unroute(sampleUrl + '?progress=true')
  // Move only artifacts created by this isolated run. Training rows and independent reports must survive.
  const originalDir = resolve(original.directory)
  assert.equal(dirname(originalDir), resolve(opts.home, 'output'))
  const file = resolve(originalDir, pick.path)
  assert.equal(dirname(file), resolve(originalDir, 'exports'))
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await sampling.click()
  await button('训练记录').click()
  await item.click()
  await task.getByLabel('采样权重').selectOption(pick.id)
  await task.getByLabel('正向提示词').fill('blue')
  await rename(file, file + '.moved')
  try {
    const partial = await api(run + '/sampling')
    assert.equal(partial.base, true)
    assert.deepEqual(
      partial.missing.map((f) => f.id),
      [pick.id],
    )
    assert.equal(
      partial.exports.some((f) => f.id === pick.id),
      false,
    )
    await api(base + '/preview', withWeight.plan, 409)
    await button('核对出图数量').click()
    await task
      .getByText(/已从可选项中移除/)
      .first()
      .waitFor()
    assert.equal(await button('核对出图数量').isDisabled(), true)
    assert.equal(await task.getByLabel('正向提示词').inputValue(), 'blue')
  } finally {
    await rename(file + '.moved', file)
  }
  await button('切换任务', task).click()
  await item.click()
  await task.getByLabel('采样权重').selectOption(pick.id)
  assert.equal(await button('核对出图数量').isEnabled(), true)
  await rename(originalDir, originalDir + '-moved')
  try {
    const absent = await api(run + '/sampling')
    assert.equal(absent.base, false)
    assert.deepEqual(absent.exports, [])
    assert.ok(absent.recent.some((r) => r.id === current.id))
    await api(base + '/preview', report.plan, 409)
    await page.reload()
    await page.locator('.connection i.lit').waitFor()
    await sampling.click()
    await button('训练记录').click()
    await item.waitFor()
    assert.match(await item.innerText(), /输出不可用/)
    await item.click()
    await task.getByText('训练输出不可用', { exact: true }).waitFor()
    assert.equal(await button('核对出图数量').count(), 0)
    await task.getByLabel('生成记录').selectOption(current.id)
    await button('已标记 1', task).waitFor()
    assert.equal(await table.locator('.transfer').count(), 0)
    await button('复用采样参数', task).click()
    await task.getByLabel('对比提示词 1').waitFor()
    assert.equal(await task.getByLabel('对比提示词 1').inputValue(), report.plan.sample.prompts[0].prompt)
    await button('前往模型管理添加底模').waitFor()
  } finally {
    await rename(originalDir + '-moved', originalDir)
  }
  assert.deepEqual(await output(), proof)
  console.log('PASS missing weights, moved folder, original report and parameter reuse in local mode')
  // A reused pre-upgrade service supports verified weights without the compact API or base-only plan.
  const cap = await api('/capabilities')
  cap.features = cap.features.filter((f) => !['sampling_inputs', 'local_sampling'].includes(f))
  await page.route('**/api/v1/capabilities', (r) => r.fulfill({ json: cap }))
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const requests = []
  page.on('request', (r) => requests.push(r.url()))
  await sampling.click()
  await item.click()
  await task.getByLabel('正向提示词').fill('legacy')
  const initialNodes = await page.locator('.block').count()
  await task.getByLabel('正向提示词').press('Control+s')
  await sampling.focus()
  await page.keyboard.press('Delete')
  await page.keyboard.press('Control+d')
  assert.equal(await page.locator('dialog[open]').count(), 0)
  assert.equal(await page.locator('.block').count(), initialNodes)
  assert.equal(await task.getByLabel('正向提示词').inputValue(), 'legacy')
  assert.ok(!requests.some((url) => url.endsWith('/sampling') || url.includes('sampling=true')))
  assert.equal(await task.locator('[aria-label="采样权重"] option[value=""]').count(), 0)
  await button('核对出图数量').click()
  await generate.waitFor()
  await button('返回修改').click()
  assert.equal((await api(base)).length, history.length + 2)
  console.log(
    'PASS base and weight sampling, isolated drafts, background progress, unchanged history and weights',
  )
  console.log(
    'PASS manual only, confirmed counts, LoRA/LoKr, matrix alignment and indices, normal + EMA, baseline, prompts, favorites, cancellation, no history changes',
  )
}, opts)
