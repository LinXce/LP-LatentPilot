import assert from 'node:assert/strict'
import catalog from '../src/catalog.json' with { type: 'json' }
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, http, loadNative } from './flows.mjs'

const opts = await fixture()
const samples = resolve(opts.home, 'preview-samples')
await mkdir(samples)
opts.args.push('--data', samples)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  const field = (k) => page.locator('[id="in-' + k + '"]')
  const select = (k) =>
    page
      .locator('.block.' + k + ' header strong')
      .first()
      .click()
  const check = async () => {
    await page.locator('.topbar .primary').click()
    await page.locator('.check-tag.ready, .check-tag.failed').waitFor()
    assert.equal(
      await page.locator('.check-tag.failed').count(),
      0,
      await page.locator('.check').innerText(),
    )
  }
  const fill = async (k, value) => {
    await field(k).fill(value)
    await field(k).blur()
  }
  const template = async (name) => {
    await page.locator('.flowname').click()
    await page.locator('.workflow-picker .more-examples').click()
    await page.locator('.file-menu').getByRole('button', { name, exact: true }).click()
  }
  const library = page.locator('.library .entry')
  assert.deepEqual(
    (await library.evaluateAll((items) => items.map((item) => item.dataset.kind))).sort(),
    Object.keys(catalog.capabilities.nodes).sort(),
  )
  await click('设置')
  await click('深色主题')
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark')
  await page.screenshot({ path: 'local/canvas-dark.png' })
  await click('设置')
  await click('浅色主题')
  await click('返回画布')
  await template('MOSS 分件训练')
  await select('model')
  assert.equal(await page.locator('.module-entry').count(), 4)
  assert.equal(await field('model.transformer').count(), 0)
  await click('全部合并')
  await page.getByRole('button', { name: '收起更多参数' }).waitFor()
  assert.equal(await page.locator('.block').count(), 6)
  await field('model.transformer').waitFor()
  await click('全部拆分')
  assert.equal(await page.locator('.block').count(), 10)
  await page.keyboard.press('Control+z')
  assert.equal(await page.locator('.block').count(), 6)
  await page.keyboard.press('Control+y')
  assert.equal(await page.locator('.block').count(), 10)
  await select('dit')
  await field('model.transformer').waitFor()
  await click('DiT 权重 参数详情')
  assert.match(await page.locator('.detail').innerText(), /model\.transformer/)
  // A solid-colour fixture can't distinguish a mirrored thumbnail from a broken flip.
  const images = await page.evaluate(() =>
    [
      ['#8ed8fb', '#263c86', '#2853bc', '#f9d358'],
      ['#ffb095', '#814474', '#d16468', '#ffe99c'],
      ['#343580', '#171747', '#5852b3', '#ceeafe'],
    ].map(([sky, ink, water, sun], i) => {
      const canvas = document.createElement('canvas')
      const w = (canvas.width = [192, 160, 128][i])
      const h = (canvas.height = 160)
      const ctx = canvas.getContext('2d')
      ctx.fillStyle = sky
      ctx.fillRect(0, 0, w, h)
      ctx.fillStyle = sun
      ctx.beginPath()
      ctx.arc(w * 0.26, h * 0.3, 18, 0, 2 * Math.PI)
      ctx.fill()
      ctx.fillStyle = water
      ctx.fillRect(0, 105, w, 55)
      for (let x = 0; x < w; x += 4) {
        const y = Math.floor((32 + Math.abs(x - w * 0.74) * 1.05) / 4) * 4
        if (y >= 108) continue
        ctx.fillStyle = ink
        ctx.fillRect(x, y, 4, 108 - y)
        ctx.fillStyle = '#f8fbff'
        if (y < 60) ctx.fillRect(x, y, 4, 64 - y - (x % 12))
      }
      ctx.fillStyle = sun
      for (let j = 0; j < 4; j++) ctx.fillRect(w * 0.26 - 16 + j * 3, 112 + j * 11, 32 - j * 7, 3)
      return canvas.toDataURL('image/png').split(',')[1]
    }),
  )
  for (const [i, data] of images.entries())
    await writeFile(
      resolve(samples, ['morning.png', 'sunset.png', 'twilight.png'][i]),
      Buffer.from(data, 'base64'),
    )
  const query = page.getByLabel('搜索节点', { exact: true })
  for (const [term, kinds] of [
    ['图文对', ['subset']],
    ['数据子集', ['subset']],
    ['字幕处理', ['caption']],
    ['数据集处理', ['dataset']],
    ['MP', ['dataset', 'buckets']],
    ['LoRA 前向与反向', ['lora_kernel']],
    ['归一化与位置编码', ['norm_kernel']],
  ]) {
    await query.fill(term)
    assert.deepEqual(
      await page.locator('.library .entry').evaluateAll((rows) => rows.map((row) => row.dataset.kind)),
      kinds,
    )
  }
  await query.fill('')
  await template('数据处理与预览')
  for (const [kind, title] of [
    ['subset', '数据集'],
    ['dataset', '数据集处理'],
    ['caption', '文本标签'],
  ])
    assert.equal(await page.locator('.block.' + kind + ' header strong').innerText(), title)
  assert.equal(await field('data.resolution').count(), 0)
  await field('data.directory').click()
  await page.locator('.path-list button').filter({ hasText: 'preview-samples' }).click()
  await click('选用当前目录')
  await select('buckets')
  assert.match(await page.locator('.inspector .mp-limit').innerText(), /1\.05 MP/)
  await fill('data.resolution', '128')
  for (const kind of ['dataset', 'buckets'])
    assert.match(await page.locator('.block.' + kind).innerText(), /0\.016 MP/)
  await select('caption')
  await page.getByRole('button', { name: '收起更多参数' }).waitFor()
  await click('标签文件扩展名 参数详情')
  assert.match(await page.locator('.detail').innerText(), /data\.caption_extension/)
  await click('文本标签后缀 参数详情')
  assert.match(await page.locator('.detail').innerText(), /data\.suffix/)
  const filter = page.getByPlaceholder('搜索参数 / 原生字段')
  await filter.fill('字幕格式')
  await field('data.caption_format').waitFor()
  await filter.fill('')
  await field('data.caption_format').selectOption('fixed')
  await page.locator('.topbar .primary').click()
  await page.locator('.check-tag.failed').waitFor()
  await page.locator('.check .outline').first().click()
  await fill('data.fixed_caption', 'pixel art, lake and mountain')
  await select('subset')
  await page.locator('.inspector .adjust-open').click()
  const adjustment = page.locator('.adjustment-window')
  await adjustment.getByText(/预览设置 · 128 px/).waitFor()
  await adjustment
    .getByText(/pixel art, lake and mountain/)
    .first()
    .waitFor()
  await adjustment.getByRole('button', { name: '应用到节点' }).click()
  await adjustment.waitFor({ state: 'hidden' })
  await select('caption')
  await check()
  assert.match(await page.locator('.preview-overview').innerText(), /1 个数据集/)
  assert.match(await page.locator('.preview-overview').innerText(), /1 条不同的文本标签/)
  const cards = page.locator('.preview-grid figure')
  assert.match(await cards.first().innerText(), /128 × 112 · 0\.014 MP/)
  assert.equal(await cards.count(), 6)
  await page.waitForFunction(() =>
    [...document.querySelectorAll('.preview-grid img')].every((i) => i.naturalWidth > 0),
  )
  assert.match(await cards.nth(1).innerText(), /水平翻转/)
  assert.match(await cards.first().innerText(), /pixel art, lake and mountain/)
  const mismatch = await page.locator('.preview-grid img').evaluateAll((imgs) => {
    const { naturalWidth: w, naturalHeight: h } = imgs[0]
    const canvas = document.createElement('canvas')
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')
    ctx.drawImage(imgs[0], 0, 0)
    const original = ctx.getImageData(0, 0, w, h).data
    ctx.translate(w, 0)
    ctx.scale(-1, 1)
    ctx.drawImage(imgs[1], 0, 0)
    const flipped = ctx.getImageData(0, 0, w, h).data
    return original.reduce((total, v, k) => total + Math.abs(v - flipped[k]), 0) / original.length
  })
  assert.ok(mismatch < 5, 'Expected mirrored pixels within JPEG tolerance, got ' + mismatch)
  assert.equal(await page.locator('.check .primary').count(), 0)
  assert.equal((await api('/runs')).total, 0)
  await page.screenshot({ path: 'local/preview-dialog.png' })
  await click('返回画布')
  await page.locator('button[title="适应视图 (F)"]').click()
  assert.equal(await page.locator('.sample-strip img').count(), 3)
  await page.locator('.sample-strip').click()
  assert.equal(await cards.count(), 6)
  await click('返回画布')
  await select('augment')
  await field('data.flip').click()
  assert.equal(await page.locator('.sample-strip img').count(), 0)
  await page.locator('button[title="适应视图 (F)"]').click()
  await page.locator('.preview .outline').click()
  await page.locator('.check-tag.ready').waitFor()
  assert.equal(await cards.count(), 3)
  await click('返回画布')
  await page.waitForTimeout(450)
  assert.ok(!(await page.evaluate(() => localStorage.getItem('lp.canvas.workflow.v1'))).includes('jpeg'))
  await page.screenshot({ path: 'local/modules-preview.png' })
  console.log('PASS theme persistence, split/join, undo, data-only preview and validation focus')

  const native = opts.native.replace('[training]', '[training]\nloss = "mae"')
  await loadNative(page, native)
  await check()
  await click('原生 TOML')
  const compact = await page.locator('.check pre').innerText()
  await click('返回画布')
  await select('train')
  await click('全部拆分')
  await check()
  await click('原生 TOML')
  assert.equal(await page.locator('.check pre').innerText(), compact)
  await click('返回画布')
  await select('loss')
  // In the expanded navigation layout a large graph fits in overview mode.
  // Exercise the same card zoom an editor uses instead of forcing the viewport.
  const lossCard = page.locator('.block.loss').first()
  if (await lossCard.evaluate((el) => el.classList.contains('compact'))) {
    assert.match(await lossCard.getAttribute('title'), /双击放大/)
    await lossCard.locator('header strong').dblclick()
    await page.locator('.block.loss:not(.compact)').first().waitFor()
  }
  assert.equal(await field('training.loss').inputValue(), 'mae')
  const inlineLoss = page.getByRole('combobox', { name: '损失函数 · 节点内编辑' })
  const delta = page.getByRole('spinbutton', { name: 'Huber 转折点 · 节点内编辑' })
  await inlineLoss.selectOption('huber')
  assert.equal(await field('training.loss').inputValue(), 'huber')
  await delta.fill('-0.35')
  await delta.press('Enter')
  assert.equal(await delta.inputValue(), '1')
  await delta.fill('0.35')
  await delta.press('Enter')
  assert.equal(await field('training.huber_delta').inputValue(), '0.35')
  await field('training.loss').selectOption('mse')
  assert.equal(await inlineLoss.inputValue(), 'mse')
  assert.equal(await delta.count(), 0)
  await field('training.loss').selectOption('huber')
  assert.equal(await delta.inputValue(), '0.35')
  assert.equal(await field('training.huber_delta').inputValue(), '0.35')
  await page.locator('button[title="适应视图 (F)"]').click()
  await select('runtime')
  await click('全部拆分')
  await select('precision')
  assert.equal(await field('runtime.device').inputValue(), 'cpu')
  assert.equal(await field('training.precision').inputValue(), 'fp32')
  assert.ok(await field('runtime.compute_mode').locator('[value=fast_int8]').isDisabled())
  await page.locator('.block.precision header strong').dblclick()
  const linkedMode = page.locator('.block.runtime [data-param="runtime.compute_mode"] select')
  assert.match(await linkedMode.getAttribute('aria-label'), /编辑来源/)
  assert.ok(await linkedMode.locator('[value=fast_int8]').isDisabled())
  assert.equal(await linkedMode.inputValue(), await field('runtime.compute_mode').inputValue())
  assert.ok(
    await page
      .getByRole('combobox', { name: '训练计算模式 · 节点内编辑' })
      .locator('[value=fast_int8]')
      .isDisabled(),
  )
  await page.locator('button[title="适应视图 (F)"]').click()
  await select('noise')
  await field('training.timestep').selectOption('uniform')
  await select('ema')
  await fill('training.ema_window', '0.1')
  await select('output')
  const exportEma = field('output.export_ema')
  assert.equal(await exportEma.getAttribute('aria-checked'), 'true')
  await page.locator('.inspector [data-parameter="output.export_ema"] [title="恢复默认"]').click()
  assert.equal(await exportEma.getAttribute('aria-checked'), 'false')
  await exportEma.click()
  await check()
  assert.match(await page.locator('.save-summary').innerText(), /普通 \+ EMA/)
  await click('生效参数')
  await page.getByLabel('筛选生效参数').fill('training.huber_delta')
  assert.match(await page.locator('.source-row').innerText(), /0\.35/)
  assert.equal(await page.locator('.source-row button').innerText(), '损失函数')
  await click('原生 TOML')
  const submitted = await page.locator('.check pre').innerText()
  assert.match(submitted, /huber_delta = 0\.35/)
  assert.match(submitted, /export_ema = true/)
  await click('排队运行')
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snap = await api('/runs/' + id + '/snapshot')
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8'))
  assert.equal(snap.native.trim(), submitted.trim())
  assert.equal(snap.flow.nodes.find((n) => n.kind === 'train').params['training.loss'], undefined)
  assert.equal(snap.config.training.loss, 'huber')
  assert.equal(snap.config.training.huber_delta, 0.35)
  assert.equal(snap.config.training.timestep, 'uniform')
  assert.equal(snap.config.training.ema_window, 0.1)
  assert.equal(snap.config.output.export_ema, true)
  assert.deepEqual(
    row.result.exports
      .filter((e) => e.final)
      .map((e) => e.ema)
      .sort(),
    [false, true],
  )
  assert.equal(snap.config.runtime.device, 'cpu')
  const expected = structuredClone(snap.config)
  expected.output.directory = row.directory
  expected.output.parent = ''
  assert.deepEqual(actual.config, expected)
  assert.equal(row.result.integrity, 'verified')
  await page.screenshot({ path: 'local/modules-trained.png' })
  console.log('PASS expanded CPU workflow, preflight TOML, snapshot, resolved worker config and output', id)
}, opts)
