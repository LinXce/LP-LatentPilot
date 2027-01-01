// A file-only UI check. No service, local resources, model access or worker.
import assert from 'node:assert/strict'
import { mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { browser } from './chrome.mjs'

const url = pathToFileURL(resolve(process.env.LP_CANVAS_DIST || 'dist', 'index.html')).href
const shots = process.env.LP_CANVAS_SHOTS
const chrome = await browser({ showScrollbars: true })
const errors = []
const key = 'lp.canvas.workflow.v1'
const button = (root, name) => root.getByRole('button', { name, exact: true })
const field = (root, name) => root.locator('[data-parameter="' + name + '"]')
const number = (root, name) => field(root, name).locator('input[type="number"]')
const draft = (page) => page.evaluate((k) => JSON.parse(localStorage.getItem(k)), key)
const save = async (page) => {
  await page.keyboard.press('Control+s')
  const backup = await page.evaluate(
    (k) =>
      JSON.parse(localStorage.getItem(Object.keys(localStorage).find((p) => p.startsWith(k + '.recent.')))),
    key,
  )
  assert.ok(backup, 'Ctrl+S must archive the current draft synchronously')
  await page.waitForFunction(
    ([k, count]) => JSON.parse(localStorage.getItem(k)).nodes.length === count,
    [key, backup.nodes.length],
  )
  assert.deepEqual((await draft(page)).nodes, backup.nodes)
  return backup
}
async function open(viewport, design = 'classic', theme = 'light', flow) {
  const page = await chrome.newPage({ viewport })
  page.setDefaultTimeout(5500)
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(msg.text().slice(0, 200))
  })
  await page.route(/^https?:/, (route) => {
    errors.push('unexpected network request')
    return route.abort()
  })
  await page.addInitScript(
    ({ design, theme, flow, key }) => {
      for (const [k, v] of Object.entries({ design, theme })) localStorage.setItem('lp.canvas.' + k, v)
      if (flow && !localStorage.getItem(key)) localStorage.setItem(key, JSON.stringify(flow))
    },
    { design, theme, flow, key },
  )
  await page.goto(url)
  await page.locator('.stage').waitFor()
  await button(page.locator('.nav-rail'), '简洁配置').click()
  await page.locator('.simple-config').waitFor()
  assert.equal(await page.locator('.stage,.training-panel').count(), 0)
  return page
}
async function layout(page, name) {
  await page.evaluate(() => document.fonts.ready)
  await page.evaluate(async () => {
    const active = document
      .getAnimations()
      .filter((a) => Number(a.effect?.getComputedTiming().endTime) < 1000)
    await Promise.allSettled(active.map((a) => a.finished))
  })
  const overflow = await page.evaluate(() =>
    [
      document.documentElement,
      ...document.querySelectorAll(
        '.simple-config,.simple-scroll,.simple-group,.field,.control,.settings-toolbar,.topbar,.parameter-scroll',
      ),
    ]
      .filter((el) => el.clientWidth && el.scrollWidth > el.clientWidth + 2)
      .map((el) => [el.className, el.dataset.parameter, el.clientWidth, el.scrollWidth]),
  )
  if (shots) {
    mkdirSync(shots, { recursive: true })
    await page.screenshot({ path: resolve(shots, name + '.png') })
  }
  assert.deepEqual(overflow, [], name)
}
try {
  const page = await open({ width: 1440, height: 900 })
  const simple = page.locator('.simple-config')
  const index = simple.locator('.simple-index')
  assert.equal(await simple.locator('.simple-group').count(), 6)
  await layout(page, 'simple-classic')
  await page.waitForFunction((k) => !!localStorage.getItem(k), key)
  const original = await draft(page)
  await field(simple, 'data.caption_format').locator('select').selectOption('fixed')
  await field(simple, 'data.fixed_caption').waitFor()
  await field(simple, 'data.caption_format').locator('select').selectOption('text')
  await button(simple, '按配比设置').click()
  await number(simple, 'data.sampling_share').fill('3')
  await button(simple, '按重复设置').click()
  await number(simple, 'data.repeats').waitFor()
  await button(simple, '按MP设置').click()
  await number(simple, 'data.megapixels').fill('0.75')
  await button(simple, '按轮次设置').first().click()
  await number(simple, 'training.max_epochs').fill('15')
  await number(simple, 'training.batch_size').fill('2')
  await number(simple, 'lora.rank').fill('32')
  await number(simple, 'lora.alpha').fill('128')
  await button(simple, '查看微调方式详细设置').click()
  const panel = page.locator('.training-panel')
  await panel.locator('[data-section="adapter"] .form-more[aria-expanded="true"]').waitFor()
  for (const [name, value] of Object.entries({
    'lora.rank': '32',
    'lora.alpha': '128',
    'training.max_epochs': '15',
    'training.batch_size': '2',
    'data.megapixels': '0.75',
  }))
    assert.equal(await number(panel, name).inputValue(), value, name)
  await number(panel, 'lora.rank').fill('24')
  await panel.locator('.simple-link').click()
  assert.equal(await number(simple, 'lora.rank').inputValue(), '24')
  await page.keyboard.press('Control+z')
  assert.equal(await number(simple, 'lora.rank').inputValue(), '32')
  await button(simple, '添加训练加速').click()
  await button(simple, '添加优化器').click()
  await button(index, '显存与加速').click()
  assert.equal(await button(index, '显存与加速').getAttribute('aria-current'), 'step')
  await simple.locator('.strategy-setting').waitFor()
  const checkpoint = field(simple, 'training.gradient_checkpointing').locator('select')
  assert.equal(await checkpoint.inputValue(), 'auto')
  assert.deepEqual(await checkpoint.locator('option').allTextContents(), ['自动', '开启', '关闭'])
  assert.equal(await field(simple, 'runtime.auto_checkpoint').count(), 0)
  await checkpoint.selectOption('false')
  assert.equal(await checkpoint.inputValue(), 'false')
  await checkpoint.selectOption('auto')
  await page.keyboard.press('Control+z')
  assert.equal(await checkpoint.inputValue(), 'false')
  await checkpoint.selectOption('auto')
  await layout(page, 'simple-output')
  const changed = await save(page)
  const params = (flow, id) => flow.nodes.find((n) => n.id === id).params
  assert.equal(params(changed, 'adapter')['lora.rank'], 32)
  assert.equal(params(changed, 'adapter')['lora.alpha'], 128)
  assert.equal(params(changed, 'train')['training.max_epochs'], 15)
  assert.equal(params(changed, 'train')['training.batch_size'], 2)
  assert.equal(params(changed, 'dataset')['data.megapixels'], 0.75)
  const runtime = changed.nodes.find((n) => n.kind === 'runtime')
  assert.equal(runtime.params['runtime.auto_checkpoint'], true)
  assert.equal(runtime.params['training.gradient_checkpointing'], undefined)
  assert.equal(changed.nodes.length, original.nodes.length + 2)
  assert.equal(changed.edges.length, original.edges.length + 2)
  await button(simple, '返回画布').click()
  await page.locator('.stage').waitFor()
  assert.equal(await page.locator('.block').count(), changed.nodes.length)
  await page.reload()
  await button(page.locator('.nav-rail'), '简洁配置').click()
  assert.equal(await number(simple, 'lora.rank').inputValue(), '32')
  assert.equal(await checkpoint.inputValue(), 'auto')
  await page.close()

  const multi = structuredClone(original)
  for (const id of ['train', 'output']) {
    const node = multi.nodes.find((n) => n.id === id)
    multi.nodes.push({
      ...node,
      id: id + '2',
      label: id + ' B',
      params: id === 'train' ? { 'training.batch_size': 3 } : { 'output.name': 'B' },
    })
  }
  multi.edges.push(
    ...multi.edges.filter((e) => e.target === 'train').map((e) => ({ ...e, target: 'train2' })),
    { source: 'train2', target: 'output2', port: 'output', out: 'output' },
  )
  const narrow = await open({ width: 1030, height: 730 }, 'minimal', 'dark', multi)
  const form = narrow.locator('.simple-config')
  await form.locator('[data-owner="adapter"] .shared-note').waitFor()
  await layout(narrow, 'simple-minimal-dark')
  await number(form, 'training.batch_size').fill('4')
  await narrow.getByLabel('训练目标', { exact: true }).selectOption('train2')
  assert.equal(await number(form, 'training.batch_size').inputValue(), '3')
  assert.equal(await field(form, 'output.name').locator('input').inputValue(), 'B')
  await number(form, 'lora.rank').fill('20')
  await narrow.getByLabel('训练目标', { exact: true }).selectOption('train')
  assert.equal(await number(form, 'training.batch_size').inputValue(), '4')
  assert.equal(await number(form, 'lora.rank').inputValue(), '20')
  await narrow.setViewportSize({ width: 730, height: 625 })
  await button(form.locator('.simple-index'), '训练').click()
  await narrow.waitForFunction(() => {
    const section = document.querySelector('.simple-group[data-step="train"]')
    const root = document.querySelector('.simple-scroll')
    return section.getBoundingClientRect().top - root.getBoundingClientRect().top < 12
  })
  await layout(narrow, 'simple-narrow')
  await button(form, '训练面板').click()
  await narrow.locator('.training-panel').waitFor()
  await layout(narrow, 'panel-narrow')
  await narrow.getByLabel('参数范围', { exact: true }).selectOption('true')
  await narrow.locator('[data-section="train2"]').waitFor()
  await narrow.close()
  const empty = await open({ width: 900, height: 640 }, 'classic', 'dark', {
    ...original,
    nodes: [],
    edges: [],
    target: '',
  })
  await empty.locator('.simple-empty').waitFor()
  await layout(empty, 'simple-empty')
  await empty.close()
  assert.deepEqual(errors, [])
  console.log(
    'Offline simple config: both designs, multi-target editing, units, undo, restoration and layout OK',
  )
} finally {
  await chrome.close()
}
