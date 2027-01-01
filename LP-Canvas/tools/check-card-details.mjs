import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
opts.showScrollbars = true
await withPage(async (page, server) => {
  const { api } = await http(server)
  const card = (kind) => page.locator('.stage .block.' + kind).first()
  const toggle = (kind) => card(kind).locator('.details-toggle')
  const field = (kind, key, tag = 'input') => card(kind).locator('[data-param="' + key + '"] ' + tag)
  const edit = async (kind, key, value) => {
    const entry = field(kind, key)
    await entry.fill(String(value))
    await entry.press('Enter')
    assert.equal(await entry.inputValue(), String(value))
  }
  const fit = () => page.getByTitle('适应视图 (F)').click()
  await page.setViewportSize({ width: 2050, height: 1280 })
  await fit()
  const oldPos = await card('dataset').boundingBox()
  const dirty = page.locator('.page-tab[aria-selected=true] .dirty')
  const before = await dirty.count()
  assert.equal(await field('adapter', 'lora.alpha').inputValue(), '16')
  assert.equal(await field('adapter', 'lora.rank_dropout').count(), 0)
  assert.match(await toggle('adapter').innerText(), /展开详细设置\s*· \d+ 项/)
  await toggle('adapter').press('Enter')
  assert.equal(await toggle('adapter').getAttribute('aria-expanded'), 'true')
  const after = await card('dataset').boundingBox()
  const adapter = await card('adapter').boundingBox()
  assert.ok(after.y > oldPos.y && after.y > adapter.y + adapter.height)
  assert.equal(await dirty.count(), before)
  const distance = await page
    .locator('g[data-edge="dataset:data:train:data"] path')
    .first()
    .evaluate((path) => {
      const pin = document.querySelector('[data-node=dataset] [data-pin=data]').getBoundingClientRect()
      const p = path.getPointAtLength(0).matrixTransform(path.getScreenCTM())
      return Math.hypot(p.x - pin.x - pin.width / 2, p.y - pin.y - pin.height / 2)
    })
  assert.ok(distance < 2.5, 'wire must follow new position (' + distance + ')')
  await toggle('adapter').press('Space')
  assert.deepEqual(await card('dataset').boundingBox(), oldPos)
  assert.equal(await dirty.count(), before)
  assert.equal(await field('output', 'output.precision', 'select').count(), 1)
  await card('output').getByRole('button', { name: '同时', exact: true }).click()
  assert.equal(await field('output', 'training.save_every_epochs').inputValue(), '1')
  await toggle('output').click()
  const short = card('output').locator('.inline-extras')
  assert.equal(await field('output', 'output.precision', 'select').count(), 1)
  assert.ok(
    await short.evaluate((n) => n.clientHeight === n.scrollHeight && !n.classList.contains('scrollable')),
  )
  await toggle('output').click()
  await page.keyboard.press('Control+z')
  assert.equal(await field('output', 'training.save_every_epochs').count(), 0)
  assert.equal(await dirty.count(), before)
  const heading = card('adapter').getByLabel('折叠或展开节点')
  await toggle('adapter').click()
  await heading.click()
  assert.equal(await toggle('adapter').count(), 0)
  await heading.click()
  assert.equal(await toggle('adapter').getAttribute('aria-expanded'), 'true')
  await edit('adapter', 'lora.module_dropout', 0.1)
  await edit('adapter', 'lora.rank_dropout', 0.2)
  await toggle('adapter').click()
  assert.match(await toggle('adapter').innerText(), /已改 2/)
  await toggle('adapter').click()
  const method = field('adapter', 'components.adapter', 'select')
  await method.selectOption('lokr')
  await edit('adapter', 'lokr.rank', 4)
  await edit('adapter', 'lokr.alpha', 3)
  await edit('adapter', 'lokr.rank_dropout', 0.15)
  await edit('adapter', 'lokr.rank', 0)
  assert.equal(await field('adapter', 'lokr.alpha').count(), 0)
  assert.equal(await field('adapter', 'lokr.rank_dropout').count(), 0)
  await edit('adapter', 'lokr.rank', 4)
  assert.equal(await field('adapter', 'lokr.alpha').inputValue(), '3')
  assert.equal(await field('adapter', 'lokr.rank_dropout').inputValue(), '0.15')
  await method.selectOption('lora')
  assert.equal(await field('adapter', 'lora.rank_dropout').inputValue(), '0.2')
  await page.waitForTimeout(450)
  const local = await page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  assert.equal(local.nodes.find((n) => n.id === 'dataset').y, 235)
  assert.ok(local.nodes.every((n) => !('expanded' in n)))
  console.log('PASS inline settings, keyboard controls, anchors, folded state, drafts and LoKr full mode')

  await loadNative(page, opts.native.replace('[training]', '[training]\noptimizer="muon"'))
  await fit()
  await edit('adapter', 'lora.alpha', 6)
  await toggle('adapter').click()
  await edit('adapter', 'lora.module_dropout', 0.1)
  await edit('adapter', 'lora.rank_dropout', 0.2)
  await toggle('adapter').click()
  const pos = await card('runtime').boundingBox()
  await toggle('runtime').click()
  assert.equal(await field('runtime', 'training.precision', 'select').inputValue(), 'fp32')
  await field('runtime', 'training.adapter_precision', 'select').selectOption('bf16')
  const panel = card('runtime').locator('.inline-extras')
  const controls = await toggle('runtime').getAttribute('aria-controls')
  assert.equal(controls, await panel.getAttribute('id'))
  const geometry = await panel.evaluate((n) => [
    n.clientHeight,
    n.scrollHeight,
    n.offsetHeight,
    n.offsetWidth - n.clientWidth,
  ])
  assert.equal(geometry[0], 5 * 32 + 4 * 6)
  assert.ok(geometry[1] > geometry[0] && geometry[3] > 0)
  const anchor = await toggle('runtime').boundingBox()
  const surface = page.locator('.surface')
  const unchanged = await surface.getAttribute('style')
  const rect = await panel.boundingBox()
  const x = rect.x + rect.width - 3
  await page.mouse.move(x, rect.y + 15)
  await page.mouse.down()
  await page.mouse.move(x, rect.y + rect.height - 4, { steps: 15 })
  await page.mouse.up()
  const end = (el) => el.scrollTop + el.clientHeight >= el.scrollHeight - 1
  await page.waitForFunction(end, await panel.elementHandle())
  await page.mouse.move(rect.x + 50, rect.y + rect.height - 20)
  await page.mouse.wheel(0, 110)
  await page.waitForTimeout(140)
  assert.deepEqual(await toggle('runtime').boundingBox(), anchor)
  assert.equal(await surface.getAttribute('style'), unchanged)
  const bottomInput = panel.locator('input[type="number"]').last()
  await bottomInput.click()
  const value = await bottomInput.inputValue()
  await page.mouse.wheel(0, -120)
  await page.waitForFunction(
    (el) => el.scrollTop + el.clientHeight < el.scrollHeight - 1,
    await panel.elementHandle(),
  )
  assert.equal(await bottomInput.inputValue(), value)
  await panel.press('Home')
  await page.waitForFunction((el) => el.scrollTop === 0, await panel.elementHandle())
  await page.mouse.move(rect.x + 33, rect.y + 20)
  await page.mouse.wheel(0, -190)
  await page.waitForTimeout(140)
  assert.equal(await surface.getAttribute('style'), unchanged)
  await panel.press('Space')
  await page.waitForFunction((el) => el.scrollTop > 0, await panel.elementHandle())
  assert.equal(await page.locator('.port-menu').count(), 0)
  await panel.press('Delete')
  assert.equal(await card('runtime').count(), 1)
  await panel.press('End')
  await page.waitForFunction(end, await panel.elementHandle())
  assert.deepEqual(await toggle('runtime').boundingBox(), anchor)
  assert.equal(await surface.getAttribute('style'), unchanged)
  console.log(
    'PASS draggable scrollbar, five-row limit, fixed controls, focused number, keyboard and scroll boundaries',
  )
  await toggle('runtime').click()
  assert.deepEqual(await card('runtime').boundingBox(), pos)
  await field('output', 'output.precision', 'select').selectOption('fp16')
  await field('optimizer', 'training.schedule', 'select').selectOption('polynomial')
  await edit('optimizer', 'training.warmup_steps', 1)
  await toggle('optimizer').click()
  await edit('optimizer', 'training.warmup_start_ratio', 0.2)
  await edit('optimizer', 'training.hold_steps', 1)
  await edit('optimizer', 'training.lr_power', 1.5)
  await card('optimizer').locator('.warmup-mode').getByRole('button', { name: '按比例设置' }).click()
  await edit('optimizer', 'training.warmup_ratio', 0.25)
  assert.equal(await field('optimizer', 'training.warmup_steps').count(), 0)
  await field('optimizer', 'training.schedule', 'select').selectOption('cosine_restarts')
  assert.equal(await field('optimizer', 'training.lr_power').count(), 0)
  assert.equal(await field('optimizer', 'training.lr_cycles').inputValue(), '2')
  await field('optimizer', 'training.schedule', 'select').selectOption('polynomial')
  assert.equal(await field('optimizer', 'training.lr_power').inputValue(), '1.5')
  const last = card('optimizer').locator('.inline-extras .card-setting').last()
  await card('optimizer').locator('.inline-extras').press('End')
  await page.waitForFunction(end, await card('optimizer').locator('.inline-extras').elementHandle())
  assert.ok(
    await last.evaluate((el) => {
      const b = el.getBoundingClientRect()
      return el.contains(document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2))
    }),
    'the last row must clear the canvas toolbar',
  )
  await toggle('optimizer').click()
  await card('adapter').locator('.corner').press('ArrowRight')
  await card('adapter').locator('.edge').press('ArrowRight')
  await card('adapter').locator('.bottom').press('End')
  await page.locator('.topbar .primary').click()
  const dialog = page.locator('dialog.check')
  await dialog.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 60000 })
  assert.equal(await dialog.locator('.check-tag.failed').count(), 0, await dialog.innerText())
  const summary = await dialog.locator('.submit-summary').innerText()
  for (const text of [
    'Alpha 6',
    '底模文件 FP32',
    '加载后 FP32',
    '计算 FP32',
    '微调 BF16',
    '导出 FP16',
    '预热 1 步 / 25%',
    '指数 1.5',
    '峰值保持 1 步',
  ])
    assert.ok(summary.includes(text), summary)
  await dialog.getByRole('button', { name: '原生 TOML' }).click()
  const native = await dialog.locator('pre').innerText()
  for (const fragment of [
    'rank_dropout = 0.2',
    'module_dropout = 0.1',
    'adapter_precision = "bf16"',
    'precision = "fp16"',
    'lr_power = 1.5',
    'hold_steps = 1',
    'warmup_ratio = 0.25',
    'warmup_start_ratio = 0.2',
  ])
    assert.ok(native.includes(fragment), fragment)
  await dialog.getByRole('button', { name: '排队运行' }).click()
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const run = await api('/runs/' + id)
  assert.equal(run.status, 'succeeded', run.error)
  assert.equal(run.result.integrity, 'verified')
  const snapshot = await api('/runs/' + id + '/snapshot')
  const resized = snapshot.flow.nodes.find((n) => n.kind === 'adapter')
  assert.equal(resized.card_scale, 1.05)
  assert.equal(resized.card_width, 246)
  assert.equal(resized.card_rows, 'all')
  assert.doesNotMatch(native, /card_scale|card_rows|card_width/)
  assert.equal(snapshot.native.trim(), native.trim())
  assert.equal(snapshot.config.training.warmup_steps, 0)
  assert.equal(snapshot.config.training.warmup_ratio, 0.25)
  const worker = JSON.parse(await readFile(resolve(run.directory, 'resolved.json'), 'utf8')).config
  const expected = structuredClone(snapshot.config)
  Object.assign(expected.output, { directory: run.directory, parent: '' })
  assert.deepEqual(worker, expected)
  const data = await readFile(resolve(run.directory, 'exports', 'same.safetensors'))
  const header = JSON.parse(data.subarray(8, 8 + Number(data.readBigUInt64LE())).toString('utf8'))
  assert.equal(header.__metadata__.output_precision, 'fp16')
  for (const [name, entry] of Object.entries(header))
    if (name !== '__metadata__') assert.equal(entry.dtype, name.endsWith('.alpha') ? 'F32' : 'F16')
  console.log('PASS card edits → CPU Muon preflight → task snapshot → resolved config → FP16 safetensors')
}, opts)
