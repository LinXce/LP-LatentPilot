import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, loadNative } from './flows.mjs'
import { offline } from '../src/flow/graph.ts'
import { withPage } from './with-engine.mjs'
const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const card = (kind) => page.locator('.block.' + kind).first()
  const option = (kind, key, sel = 'input') => card(kind).locator('[data-param="' + key + '"] ' + sel)
  const form = page.locator('.training-panel')
  const search = page.getByLabel('搜索训练参数', { exact: true })
  const open = async () => {
    if (await page.locator('[title="打开参数"]').isVisible())
      await page.locator('[title="打开参数"]').click()
    await button('展开训练面板').click()
  }
  const back = () => button('返回画布', form).click()
  const fit = () => page.locator('button[title="适应视图 (F)"]').click()
  const field = (key, root = form) => root.locator('[data-parameter="' + key + '"] .control')
  const fill = async (input, value, key = 'Tab') => {
    await input.fill(value)
    await input.press(key)
  }
  const xy = (kind) => card(kind).evaluate((el) => el.style.transform)
  const zoom = page.locator('[title="恢复 100%"]')
  const rank = option('adapter', 'lora.rank')
  const toggle = option('model', 'model.offline', 'button')
  const start = await xy('adapter')
  // Keep the cursor in a gap between cards. Hovering or clipping a screenshot to
  // one field can trigger a repaint and mask stale, upscaled text elsewhere.
  const rect = await card('adapter').boundingBox()
  const rankInput = await rank.elementHandle()
  await page.mouse.move(rect.x + rect.width + 18, rect.y + rect.height * 0.64)
  // The initial fit depends on how many columns the template uses.
  const initialZoom = await page
    .locator('.surface')
    .evaluate((n) => new DOMMatrix(getComputedStyle(n).transform).a)
  for (let i = 0; i < Math.ceil(Math.log(1.6 / initialZoom) / 0.22); i++) await page.mouse.wheel(0, -110)
  await page.waitForFunction(() => {
    const style = getComputedStyle(document.querySelector('.surface'))
    return new DOMMatrix(style.transform).a > 1.5 && style.willChange === 'auto'
  })
  assert.ok(await rankInput.evaluate((input) => input.isConnected))
  await fit()
  // Both sides of the overview threshold should animate. No layout jump for the wires.
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await page.locator('.animate-cards').waitFor()
  await page.evaluate(() => {
    // The header uses CSS and the detail uses Web Animations. Observe the
    // rendered fade in both directions, including the non-interactive exit.
    const state = (window.cardMotion = { header: false, entering: false, leaving: false })
    const sample = () => {
      const card = document.querySelector('.adapter.block')
      const heading = card?.querySelector('header')
      if (heading?.getAnimations().some((a) => a.transitionProperty === 'transform')) state.header = true
      const detail = card?.querySelector('.card-detail')
      if (detail) {
        const alpha = Number(getComputedStyle(detail).opacity)
        if (alpha > 0 && alpha < 1) {
          if (detail.inert) state.leaving = true
          else if (state.leaving) state.entering = true
        }
      }
      if (!state.entering) requestAnimationFrame(sample)
    }
    requestAnimationFrame(sample)
  })
  for (let i = 0; i < 4; i++) await button('缩小').click()
  await page.locator('.adapter.compact').waitFor()
  await page.locator('.adapter .card-detail').waitFor({ state: 'detached' })
  assert.ok(await page.evaluate(() => window.cardMotion.header && window.cardMotion.leaving))
  assert.equal((await card('adapter').locator('.pin').count()) > 0, true)
  assert.equal(await rank.count(), 0)
  await card('adapter').locator('header strong').dblclick()
  await rank.waitFor()
  await page.waitForFunction(() => window.cardMotion.entering)
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.locator('.animate-cards').waitFor({ state: 'detached' })
  assert.equal(
    await card('adapter')
      .locator('.card-detail')
      .evaluate((el) => getComputedStyle(el).opacity),
    '1',
  )
  await fit()
  assert.equal(await xy('adapter'), start)
  // Plain values can be edited with the inspector closed, including Esc/invalid rollback.
  await page.locator('button[title="收起参数"]').click()
  await page.locator('.inspector').waitFor({ state: 'detached' })
  await fill(rank, '8', 'Enter')
  await fill(rank, '12', 'Escape')
  assert.equal(await rank.inputValue(), '8')
  await fill(rank, '-1', 'Enter')
  assert.equal(await rank.inputValue(), '8')
  const alg = option('adapter', 'components.adapter', 'select')
  const fonts = await page.locator('.card-setting :is(input, select, b)').evaluateAll((fields) =>
    fields.map((field) => {
      const { fontFamily, fontSize, fontWeight } = getComputedStyle(field)
      return [fontFamily, fontSize, fontWeight].join(' ')
    }),
  )
  assert.equal(new Set(fonts).size, 1)
  if (
    await page.evaluate(() =>
      CSS.supports('(appearance: base-select) and selector(select::picker(select))'),
    )
  ) {
    // Exercise the open picker. selectOption() alone bypasses the menu and its wheel events.
    const priorZoom = await zoom.innerText()
    await alg.click()
    assert.ok(
      await alg.evaluate((el) => {
        const [current, next] = el.options
        const style = getComputedStyle(current)
        return (
          el.matches(':open') &&
          current.getBoundingClientRect().height >= 30 &&
          style.textAlignLast === 'left' &&
          style.backgroundColor !== getComputedStyle(next).backgroundColor
        )
      }),
    )
    await alg.locator('option').first().dispatchEvent('wheel', { deltaY: 110 })
    assert.equal(await zoom.innerText(), priorZoom)
    await page.keyboard.press('ArrowDown')
    await page.keyboard.press('Escape')
    assert.equal(await alg.inputValue(), 'lora')
    await alg.click()
    await page.keyboard.press('ArrowDown')
    await page.keyboard.press('Enter')
    assert.equal(await alg.inputValue(), 'dora')
    await alg.click()
    await page.keyboard.press('ArrowDown')
    await page.keyboard.press('Enter')
    assert.equal(await alg.inputValue(), 'lokr')
  } else await alg.selectOption('lokr')
  assert.equal(
    await option('adapter', 'lokr.rank').inputValue(),
    String(offline.catalogs['moss_image_base/lokr'].fields['lokr.rank'].default),
  )
  await alg.selectOption('lora')
  assert.equal(await rank.inputValue(), '8')
  const prior = await toggle.getAttribute('aria-checked')
  await toggle.click()
  assert.notEqual(await toggle.getAttribute('aria-checked'), prior)
  await option('subset', 'data.directory', 'button').click()
  await page.locator('dialog[open] .path-list button').first().click()
  await button('选用当前目录').click()
  assert.match(await option('subset', 'data.directory', 'button').innerText(), /data/)
  const caption = option('subset', 'data.caption_format', 'select')
  await fill(option('subset', 'data.repeats'), '3', 'Enter')
  await caption.selectOption('fixed')
  await fill(option('subset', 'data.fixed_caption'), 'light over water', 'Enter')
  await caption.selectOption('text')
  assert.equal(await option('subset', 'data.repeats').inputValue(), '3')
  await caption.selectOption('fixed')
  assert.equal(await option('subset', 'data.fixed_caption').inputValue(), 'light over water')
  const dialog = page.locator('dialog.card-editor')
  await card('adapter').locator('.more-settings').click()
  await dialog.getByLabel('筛选节点参数').fill('lora.alpha')
  await fill(field('lora.alpha', dialog).locator('input'), '-9', 'Enter')
  assert.match(await dialog.getByRole('alert').innerText(), /已保留原值/)
  await fill(field('lora.alpha', dialog).locator('input'), '6', 'Enter')
  assert.equal(await dialog.getByRole('alert').count(), 0)
  await button('完成', dialog).click()
  assert.equal(await page.locator('.inspector').count(), 0)
  assert.equal(await xy('adapter'), start)
  await page.locator('[title="打开参数"]').click()
  await open()
  assert.equal(await page.locator('.stage,.inspector,.library').count(), 0)
  assert.equal(await field('lora.alpha').locator('input').inputValue(), '6')
  assert.equal(await field('data.fixed_caption').locator('input').inputValue(), 'light over water')
  assert.equal(await field('data.repeats').locator('input').inputValue(), '3')
  await button('定位参数', form.locator('[data-section=model]')).click()
  assert.equal(await field('model.root').locator(':focus').count(), 1)
  await button('常用', form).click()
  await page.keyboard.press('Control+f')
  assert.ok(await search.evaluate((n) => document.activeElement === n))
  await search.fill('training.seed')
  assert.equal(await field('training.seed').count(), 1)
  await search.press('Escape')
  assert.equal(await search.inputValue(), '')
  await button('已修改', form).click()
  assert.equal(await field('lora.alpha').count(), 1)
  await button('常用', form).click()
  await button('展开微调算法的更多参数', form).click()
  assert.equal(await field('lora.down_init').count(), 1)
  await button('收起微调算法的更多参数', form).click()
  assert.equal(await field('lora.down_init').count(), 0)
  assert.equal(await button('添加采样出图', form).count(), 0)
  const automatic = field('sample.enabled').getByRole('switch')
  assert.equal(await automatic.getAttribute('aria-checked'), 'false')
  assert.ok(await field('sample.prompts').getByLabel('采样提示词 1').inputValue())
  await automatic.click()
  assert.equal(await automatic.getAttribute('aria-checked'), 'true')
  await page.keyboard.press('Delete')
  assert.equal(await field('sample.prompts').count(), 1)
  await page.keyboard.press('Control+z')
  assert.equal(await automatic.getAttribute('aria-checked'), 'false')
  await page.keyboard.press('Control+y')
  assert.equal(await automatic.getAttribute('aria-checked'), 'true')
  assert.equal(await field('sample.prompts').count(), 1)
  await back()
  await fit()
  await option('prompts', 'sample.prompts', 'button.prop').click()
  await fill(dialog.getByLabel('采样提示词 1', { exact: true }), 'blue')
  await fill(dialog.getByLabel('图片 1 宽度'), '768')
  await fill(dialog.getByLabel('图片 1 高度'), '1024')
  await button('添加提示词', dialog).click()
  await fill(dialog.getByLabel('采样提示词 2', { exact: true }), 'red')
  await button('交换图片 2 宽高', dialog).click()
  await button('完成', dialog).click()
  assert.match(await option('prompts', 'sample.prompts', 'button.prop').innerText(), /2 项/)
  const previousZoom = await zoom.innerText()
  await open()
  assert.deepEqual(
    await field('sample.prompts')
      .locator('textarea')
      .evaluateAll((list) => list.map((el) => el.value)),
    ['blue', 'red'],
  )
  assert.equal(await field('sample.prompts').getByLabel('图片 1 宽度').inputValue(), '768')
  assert.equal(await field('sample.prompts').getByLabel('图片 2 高度').inputValue(), '768')
  await page.keyboard.press('Escape')
  assert.equal(await zoom.innerText(), previousZoom)
  console.log('PASS overview transitions, direct values, path, lists, undo, search and view restoration')

  // The same fields must be sent to LP-Trainer, both in a snapshot and in the worker.
  await loadNative(page, opts.native)
  if (await card('train').evaluate((n) => n.classList.contains('compact')))
    await card('train').locator('header strong').dblclick()
  await fill(option('train', 'training.max_steps'), '2', 'Enter')
  await fill(option('train', 'training.batch_size'), '2', 'Enter')
  await fill(option('output', 'output.name'), 'form-run', 'Enter')
  await open()
  assert.equal(await field('training.batch_size').locator('input').inputValue(), '2')
  assert.equal(await field('output.name').locator('input').inputValue(), 'form-run')
  await fill(field('training.batch_size').locator('input'), '10', 'Escape')
  assert.equal(await field('training.batch_size').locator('input').inputValue(), '2')
  await fill(field('training.gradient_accumulation_steps').locator('input'), '1', 'Enter')
  await button('添加优化器与学习率', form).click()
  await fill(field('training.learning_rate').locator('input'), '0.0002')
  assert.equal(await button('添加优化器与学习率', form).count(), 0)
  await button('添加续训检查点', form).click()
  const interval = field('training.checkpoint_every_epochs').locator('.interval-mode')
  assert.equal(await interval.locator('[aria-pressed=true]').innerText(), '轮次')
  assert.equal(await field('training.checkpoint_every_epochs').locator('input').inputValue(), '1')
  await button('步数', interval).click()
  await fill(field('training.checkpoint_every').locator('input'), '1')
  assert.equal(await field('training.checkpoint_every_epochs').count(), 0)
  await field('training.checkpoint_at_end').getByRole('switch').click()
  await button('添加采样出图', form).click()
  const promptList = field('sample.prompts')
  await fill(promptList.getByLabel('采样提示词 1'), 'blue lake')
  await fill(promptList.getByLabel('图片 1 宽度'), '96')
  await fill(promptList.getByLabel('图片 1 高度'), '64')
  await button('添加提示词', promptList).click()
  await fill(promptList.getByLabel('采样提示词 2'), 'forest')
  await button('交换图片 2 宽高', promptList).click()
  await fill(field('sample.steps').locator('input'), '2')
  await button('全部参数', form).click()
  await fill(field('sample.guidance').locator('input'), '1')
  const exportEma = field('output.export_ema').getByRole('switch')
  assert.equal(await exportEma.isDisabled(), true)
  assert.equal(await exportEma.getAttribute('aria-checked'), 'false')
  await fill(field('training.ema_window').locator('input'), '0.5')
  // This imported TOML predates the switch. Its implicit preference is both files.
  assert.equal(await exportEma.getAttribute('aria-checked'), 'true')
  await exportEma.click()
  await field('sample.use_ema').getByRole('switch').click()
  assert.equal(await exportEma.getAttribute('aria-checked'), 'false')
  assert.equal(await field('runtime.compute_mode').locator('[value="fast_int8"]').isDisabled(), true)
  assert.equal(
    await form.evaluate((el) => {
      const ids = [...el.querySelectorAll('[id]')].map((n) => n.id)
      return ids.length === new Set(ids).size
    }),
    true,
  )
  await page.setViewportSize({ width: 420, height: 750 })
  assert.equal(await form.getByLabel('跳转参数分组').isVisible(), true)
  await form.getByLabel('跳转参数分组').selectOption('train')
  assert.equal(await form.getByLabel('跳转参数分组').inputValue(), 'train')
  assert.equal(
    await form.evaluate((el) =>
      [
        el,
        ...el.querySelectorAll('.settings-toolbar,.parameter-scroll,.parameter-nav,.setting-cell'),
      ].every((n) => n.scrollWidth <= n.clientWidth + 1),
    ),
    true,
  )
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.locator('.topbar .primary').click()
  await button('排队运行').waitFor({ timeout: 120000 })
  assert.match(await page.locator('.save-summary').innerText(), /续训检查点 · 每 1 步，结束时不保存/)
  assert.match(await page.locator('.save-summary').innerText(), /仅普通权重/)
  await button('原生 TOML').click()
  const toml = await page.locator('.check pre').innerText()
  assert.match(toml, /learning_rate = 0\.0002/)
  assert.match(toml, /max_steps = 2/)
  assert.match(toml, /batch_size = 2/)
  assert.match(toml, /export_ema = false/)
  await button('排队运行').click()
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snap = await api('/runs/' + id + '/snapshot')
  assert.equal(snap.native.trim(), toml.trim())
  assert.equal(snap.config.output.name, 'form-run')
  assert.equal(snap.config.output.export_ema, false)
  assert.equal(snap.config.sample.use_ema, true)
  assert.equal(snap.config.training.ema_window, 0.5)
  assert.equal(snap.config.training.max_steps, 2)
  assert.equal(snap.config.training.batch_size, 2)
  assert.equal(snap.config.training.gradient_accumulation_steps, 1)
  assert.equal(snap.config.training.checkpoint_every, 1)
  assert.equal(snap.config.training.checkpoint_every_epochs, 0)
  assert.equal(snap.config.training.learning_rate, 0.0002)
  assert.deepEqual(snap.config.sample.prompts, [
    { prompt: 'blue lake', width: 96, height: 64 },
    { prompt: 'forest', width: 64, height: 96 },
  ])
  for (const kind of ['sample', 'checkpoint', 'output']) {
    const sink = snap.flow.nodes.find((n) => n.kind === kind)
    assert.ok(
      snap.flow.edges.some((e) => e.source === snap.flow.target && e.port === kind && e.target === sink.id),
    )
  }
  assert.deepEqual(
    row.result.checkpoints.map((e) => e.step),
    [1],
  )
  assert.deepEqual(
    row.result.exports.map((e) => e.step),
    [2],
  )
  assert.equal(row.result.samples.length, 2)
  assert.equal(row.result.exports[0].ema, false)
  const state = resolve(row.directory, row.result.checkpoints[0].path)
  assert.equal(JSON.parse(await readFile(resolve(state, 'manifest.json'), 'utf8')).ema, true)
  const events = (await readFile(resolve(row.directory, 'events.jsonl'), 'utf8'))
    .trim()
    .split('\n')
    .map(JSON.parse)
  assert.deepEqual(
    events.filter((e) => e.event === 'sample').map((e) => e.ema),
    [true, true],
  )
  for (const [i, expectedSize] of [
    [0, [96, 64]],
    [1, [64, 96]],
  ]) {
    const file = await readFile(resolve(row.directory, row.result.samples[i].path))
    assert.deepEqual([file.readUInt32BE(16), file.readUInt32BE(20)], expectedSize)
  }
  const worker = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8'))
  const expected = structuredClone(snap.config)
  expected.output.directory = row.directory
  expected.output.parent = ''
  assert.deepEqual(worker.config, expected)
  assert.equal(row.result.integrity, 'verified')
  await button('样图').click()
  const thumbs = page.locator('.thumbs button')
  await thumbs.nth(1).waitFor()
  assert.deepEqual(await thumbs.locator('small').allTextContents(), ['96 × 64', '64 × 96'])
  await thumbs.first().click()
  await page.getByLabel('右侧样图').selectOption({ index: 2 })
  await page
    .locator('.lightbox .warning')
    .filter({ hasText: /尺寸.*提示词/ })
    .waitFor()
  const compared = page.waitForResponse((r) => r.url().endsWith('/runs/' + id + '/snapshot'))
  await page.getByLabel('右侧样图').selectOption({ index: 1 })
  await (await compared).finished()
  await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))))
  assert.equal(await page.locator('.lightbox .warning').count(), 0)
  await page.keyboard.press('Escape')
  await button('指标').click()
  await button('查看运行参数').click()
  await button('回到草稿').waitFor()
  assert.ok(await field('training.batch_size').locator('input').isDisabled())
  assert.equal(await form.locator('.optional-settings').count(), 0)
  await back()
  await fit()
  if (await card('train').evaluate((n) => n.classList.contains('compact')))
    await card('train').locator('header strong').dblclick()
  assert.ok(await option('train', 'training.batch_size').isDisabled())
  await button('回到草稿').click()
  await open()
  assert.ok(await field('training.batch_size').locator('input').isEnabled())
  console.log('PASS panel CPU, preflight TOML, snapshot, resolved worker, read-only run and draft', id)
}, opts)
