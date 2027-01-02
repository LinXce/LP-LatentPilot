import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, writeFile, readFile, rename } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, http, loadNative } from './flows.mjs'

const opts = await fixture()
const fixtureDir = process.env.LP_FIXTURE
const root = resolve(fixtureDir, 'model')
const spare = resolve(opts.home, '模型备用盘')
await mkdir(spare)
opts.args.push('--models', spare)
const folders = ['场景训练', '留出验证'].map((x) => resolve(opts.home, x))
for (const [i, path] of folders.entries()) {
  await mkdir(path)
  // The preflight rejects shared image content across train and validation.
  execFileSync(
    process.env.LP_PYTHON,
    [
      '-I',
      '-B',
      '-c',
      'import sys; from PIL import Image; Image.new("RGB",(64,64),(41,127,int(sys.argv[1]))).save(sys.argv[2])',
      String(21 + i * 130),
      resolve(path, i + '.png'),
    ],
    { windowsHide: true },
  )
  await writeFile(resolve(path, i + '.txt'), 'local caption')
  opts.args.push('--data', path)
}
console.log('Collection fixture', opts.home)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const form = page.locator('.entry-form'),
    detail = page.locator('.shelf-detail'),
    sheet = page.locator('.resource-window')
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const click = (name, root) => button(name, root).click()
  const input = (name, root = form) => root.getByLabel(name, { exact: true })
  const fill = (name, text) => input(name).fill(text)
  const path = async (key, value) => {
    await form.locator('[id="in-' + key + '"]').click()
    await input('已授权的绝对路径').fill(value)
    await click('使用路径', form)
    await form.locator('.paths').waitFor({ state: 'hidden' })
  }
  const capture = async (key) => page.screenshot({ path: resolve(opts.home, key + '.png') })
  const bounds = async (selector) => {
    const missed = await page
      .locator(selector)
      .evaluateAll((els) =>
        els
          .filter(
            (el) =>
              el.scrollWidth > el.clientWidth + 2 ||
              el.getBoundingClientRect().right > innerWidth + 1 ||
              el.getBoundingClientRect().left < -1,
          )
          .map((el) => [el.className, el.clientWidth, el.scrollWidth]),
      )
    assert.deepEqual(
      missed,
      [],
      selector + ' @ ' + page.viewportSize().width + ' ' + JSON.stringify(missed),
    )
  }
  const save = async (name) => {
    await fill('名称', name)
    await click('保存', form)
    await form.waitFor({ state: 'detached' })
    await detail.getByRole('heading', { name, exact: true }).waitFor()
  }
  const draft = async () => {
    await page.waitForTimeout(550)
    return page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  }
  const first = async (kind) => api('/library/' + (await api('/library?kind=' + kind)).items[0].id)
  const close = async () => {
    await page.keyboard.press('Escape')
    await sheet.waitFor({ state: 'detached' })
  }
  const viewport = (width) => page.setViewportSize({ width, height: width > 800 ? 900 : 720 })
  await loadNative(page, opts.native)
  await click('模型管理')
  await click('手动添加模型')
  await click('分组与备注', form)
  await fill('路径组名称', '外置备用')
  await fill('备注', '场景 MOSS · 两处本地副本')
  await path('model.root', spare)
  await click('添加路径组')
  await fill('路径组名称', '本机完整管线')
  await path('model.root', root)
  await form.getByText('分件与搜索目录', { exact: false }).click()
  await path('model.vae', resolve(root, 'vae'))
  await path('model.search_dirs', resolve(root, 'transformer'))
  await click('设为默认', form)
  await click('上移', form)
  await click('检查本地分件', form)
  await form.getByText('查看本机分件路径').click()
  assert.match(await form.locator('.part-files').innerText(), /\.safetensors/)
  await form.getByText('查看本机分件路径').click()
  await click('复制路径组')
  await fill('名称', 'MOSS 图像模型')
  await click('保存', form)
  await form.getByRole('alert').filter({ hasText: '路径与已有组完全相同' }).waitFor()
  await click('移除路径组')
  await click('确认移除', form)
  await click('编辑路径组 1')
  await capture('model-edit')
  for (const w of [320, 375, 640, 740, 900, 1440]) {
    await viewport(w)
    await bounds(
      '.entry-form,.group-editor,.group-options,.model-bindings,.group-fields,.entry-form > .modal-content',
    )
  }
  await save('MOSS 图像模型')
  const model = await first('model')
  assert.equal(model.collection.primary, 0)
  assert.equal(model.info.paths, 4)
  assert.deepEqual(model.payload, model.collection.entries[0].params)
  assert.equal(model.collection.entries[1].name, '外置备用')
  await detail.getByText('场景 MOSS · 两处本地副本').waitFor()
  await input('搜索模型', sheet).fill('本机完整')
  await page.locator('.shelf-list strong').getByText('MOSS 图像模型', { exact: true }).waitFor()
  assert.equal(await button('选择路径组 本机完整管线').getAttribute('aria-pressed'), 'true')
  await click('选择路径组 外置备用')
  const chosenPath = await button('选择路径组 外置备用').elementHandle()
  const access = page.waitForRequest('**/api/v1/library/visit')
  await sheet.locator('.shelf-list strong').getByText('MOSS 图像模型', { exact: true }).click()
  await access
  assert.ok(await chosenPath.evaluate((el) => el.isConnected && el.getAttribute('aria-pressed') === 'true'))
  await click('填入模型路径')
  const firstGraph = await draft()
  const modelParams = (g) => g.nodes.find((n) => n.kind === 'model').params
  assert.equal(modelParams(firstGraph)['model.root'], model.collection.entries[1].params['model.root'])
  assert.equal(modelParams(firstGraph)['model.vae'], undefined)
  await page.keyboard.press('Control+z')
  await rename(spare, spare + '-offline')
  await click('模型管理')
  await detail.locator('.choice-issue').waitFor()
  await click('选择路径组 外置备用')
  assert.ok(await button('填入模型路径').isDisabled())
  await click('选择路径组 本机完整管线')
  assert.ok(await button('填入模型路径').isEnabled())
  await click('检查全部路径组')
  const totals = detail.locator('.inventory-total')
  await totals.getByText(/1 项需处理/).waitFor()
  assert.match(await totals.innerText(), /2 \/ 2/)
  await click('外置备用', totals)
  assert.ok(await button('填入模型路径').isDisabled())
  await click('选择路径组 本机完整管线')
  await detail.getByText('查看本机分件路径').waitFor()
  await capture('model')
  await click('填入模型路径')
  const chosen = await draft()
  assert.equal(modelParams(chosen)['model.vae'], model.payload['model.vae'])
  assert.deepEqual(modelParams(chosen)['model.search_dirs'], model.payload['model.search_dirs'])
  assert.ok(!JSON.stringify(chosen).includes('外置备用'))
  await rename(spare + '-offline', spare)
  console.log(
    'PASS alternatives, default, order, stale sibling, exact model selection and independent paths',
  )
  await click('数据集管理')
  await click('新建数据集')
  await click('分组与备注', form)
  await click('添加数据集', form)
  assert.ok(await input('包含子目录').isChecked())
  await click('移除数据集', form)
  await click('确认移除')
  await fill('数据集名称', '白天场景')
  await path('data.directory', folders[0])
  assert.equal(await input('重复次数').count(), 0)
  await form.getByLabel('文本标签格式').selectOption('fixed')
  await fill('固定提示词', 'clear daylight')
  await click('复制数据集')
  await fill('数据集名称', '黄昏验证')
  await path('data.directory', folders[1])
  await form.getByLabel('文本标签格式').selectOption('text')
  assert.equal(await input('仅用于验证').count(), 0)
  await fill('备注', '两套取景，验证图不参与更新')
  await click('检查图片与文本标签', form)
  await form.getByText(/张图片/).waitFor()
  await capture('data-edit')
  await save('建筑场景')
  const fresh = await first('dataset')
  assert.equal(fresh.info.validation_count, 0)
  assert.equal(fresh.collection.entries[1].params['data.fixed_caption'], undefined)
  assert.ok(!JSON.stringify(fresh.collection).includes('data.repeats'))
  // Simulate a saved entry from a previous Canvas version. Editing its
  // resource metadata must not mix held-out validation images into training.
  await close()
  fresh.collection.entries[0].params['data.repeats'] = 3
  fresh.collection.entries[1].params['data.validation_only'] = true
  delete fresh.collection.entries[1].params['data.recursive']
  await api('/library/save', {
    id: fresh.id,
    revision: fresh.revision,
    kind: fresh.kind,
    name: fresh.name,
    collection: fresh.collection,
  })
  await click('数据集管理')
  await click('选择数据集 黄昏验证')
  await detail.getByText(/旧预设保留了「仅用于验证」/).waitFor()
  await sheet.getByLabel('目标节点').selectOption(chosen.nodes.find((n) => n.kind === 'subset').id)
  await detail.getByText(/这些图片将参与训练/).waitFor()
  await sheet.getByLabel('目标节点').selectOption('dataset')
  assert.equal(await detail.getByText(/这些图片将参与训练/).count(), 0)
  await click('编辑', detail)
  assert.equal(await input('仅用于验证').count(), 0)
  assert.equal(await input('包含子目录').isChecked(), false)
  await save('建筑场景（旧预设）')
  const data = await first('dataset')
  assert.equal(data.info.validation_count, 1)
  assert.deepEqual(data.collection.entries, fresh.collection.entries)
  await click('复制', detail)
  await save('目录和标签副本')
  const duplicate = await first('dataset')
  assert.equal(duplicate.collection.entries[0].params['data.repeats'], undefined)
  assert.equal(duplicate.collection.entries[0].params['data.fixed_caption'], 'clear daylight')
  assert.equal(duplicate.collection.entries[1].params['data.validation_only'], undefined)
  await sheet.locator('.shelf-list button').filter({ hasText: data.name }).click()
  await detail.getByRole('heading', { name: data.name, exact: true }).waitFor()
  await sheet.getByLabel('目标节点').selectOption('dataset')
  await click('选择数据集 黄昏验证')
  // Hold one inspection open, then cancel. A stale response cannot start
  // another disk scan or replace the results of the next request.
  const inspect = '**/api/v1/library/inspect'
  let calls = 0,
    release
  const held = new Promise((res) => (release = res))
  await page.route(inspect, async (route) => {
    calls++
    await held
    await route.fulfill({ json: { images: 9999, examples: 9999 } }).catch(() => {})
  })
  const started = page.waitForRequest(inspect)
  await click('检查全部数据集')
  const inspected = (await started).postDataJSON()
  assert.equal(inspected.payload['data.repeats'], undefined)
  await click('停止检查')
  release()
  await page.unroute(inspect)
  assert.equal(calls, 1)
  await detail.getByText('已停止检查').waitFor()
  let busyAttempts = 0
  await page.route(inspect, (route) => {
    busyAttempts++
    return route.fulfill({ status: 409, json: { error: { message: '正在检查其他资源，请稍后重试' } } })
  })
  await click('检查全部数据集')
  await detail.getByText('正在检查其他资源，请稍后重试', { exact: true }).waitFor()
  assert.equal(busyAttempts, 1)
  assert.match(await totals.innerText(), /0 \/ 2/)
  await page.unroute(inspect)
  await click('检查全部数据集')
  await totals.getByText(/全部通过/).waitFor()
  assert.match(await totals.innerText(), /2 张图片/)
  assert.doesNotMatch(await totals.innerText(), /重复|样本/)
  await detail.getByText(/文本标签已配对/).waitFor()
  for (const w of [320, 360, 640, 740, 900, 1200, 1440]) {
    await viewport(w)
    await bounds(
      '.inline-window,.shelf-body,.shelf-target,.shelf-detail,.resource-window > footer,.collection-choices',
    )
    if (w === 360) await capture('mobile')
  }
  await capture('data')
  await click('添加全部数据集')
  const count = (flow) => flow.nodes.filter((n) => n.kind === 'subset').length
  const firstBatch = await draft()
  assert.equal(count(firstBatch), 3)
  assert.deepEqual(
    firstBatch.nodes.slice(-2).map((x) => x.params),
    data.collection.entries.map((x) => x.params),
  )
  assert.equal(firstBatch.edges.filter((e) => e.target === 'dataset' && e.port === 'subset').length, 3)
  await page.keyboard.press('Control+z')
  assert.equal(count(await draft()), 1)
  await page.keyboard.press('Control+y')
  assert.equal(count(await draft()), 3)
  await click('数据集管理')
  await sheet.getByLabel('目标节点').selectOption('dataset')
  await click('添加全部数据集')
  await detail.getByRole('alert').filter({ hasText: '相同目录' }).waitFor()
  assert.equal(count(await draft()), 3)
  await click('保存所连数据集')
  assert.equal(await form.locator('.group-list button').count(), 3)
  await save('完整数据集')
  const captured = await first('dataset')
  assert.ok(
    captured.collection.entries.every(
      ({ params }) => !('data.repeats' in params) && !('data.validation_only' in params),
    ),
  )
  await sheet.getByLabel('目标节点').selectOption('')
  await click('新建整组数据集')
  const entire = await draft()
  assert.equal(count(entire), 6)
  assert.equal(entire.nodes.filter((n) => n.kind === 'dataset').length, 2)
  await page.keyboard.press('Control+z')
  assert.equal(count(await draft()), 3)
  await click('数据集管理')
  await close()
  console.log(
    'PASS independent captions, repeats, holdout, linked batch, undo, recapture, duplicate rejection, small screens',
  )
  await page.locator('.topbar .primary').click()
  await page.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 90000 })
  assert.equal(await page.locator('.check-tag.failed').count(), 0, await page.locator('.check').innerText())
  await click('原生 TOML')
  const text = await page.locator('.check pre').innerText()
  assert.ok(!text.includes('外置备用') && !text.includes('两套取景'))
  await click('排队运行')
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 180000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const run = await api('/runs/' + id)
  assert.equal(run.status, 'succeeded', run.error)
  const snap = await api('/runs/' + id + '/snapshot')
  assert.equal(snap.native.trim(), text.trim())
  const config = JSON.parse(await readFile(resolve(run.directory, 'resolved.json'), 'utf8')).config
  assert.deepEqual(config.model, snap.config.model)
  assert.deepEqual(config.data, snap.config.data)
  assert.equal(resolve(config.model.root), root)
  assert.deepEqual(
    config.model.search_dirs.map((v) => resolve(v)),
    [resolve(root, 'transformer')],
  )
  assert.equal(resolve(config.model.vae), resolve(root, 'vae'))
  const sets = config.data.subsets
  assert.equal(sets.length, 3)
  assert.deepEqual(
    sets.slice(1).map((s) => resolve(s.directory)),
    folders,
  )
  assert.equal(sets[1].fixed_caption, 'clear daylight')
  assert.equal(sets[1].repeats, 3)
  assert.equal(sets[2].validation_only, true)
  console.log('PASS chosen group -> preflight -> exact TOML, snapshot and CPU job', id)

  // Only discard this isolated context's primary draft, leaving the server
  // library intact. The default template has one empty connected subset.
  await page.evaluate(() => localStorage.removeItem('lp.canvas.workflow.v1'))
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await click('数据集管理')
  await detail.getByRole('heading', { name: '完整数据集', exact: true }).waitFor()
  await click('接入整组')
  const connected = await draft()
  assert.equal(count(connected), 3)
  assert.equal(connected.nodes.filter((n) => n.kind === 'dataset').length, 1)
  assert.ok(connected.nodes.filter((n) => n.kind === 'subset').every((n) => n.params['data.directory']))
  await page.keyboard.press('Control+z')
  const again = await draft()
  assert.equal(count(again), 1)
  assert.deepEqual(again.nodes.find((n) => n.kind === 'subset').params, { 'data.caption_format': 'auto' })
  console.log(
    'PASS selected report, stale group, serial checks, cancellation and atomic template insertion',
  )

  // Choose the last option, outside the first row/column on both layouts.
  const rows = Array.from({ length: 19 }, (_, i) => ({
    name: '本机管线 ' + (i + 1),
    params: {
      'components.base_model': 'moss_image_base',
      'model.root': model.collection.entries[1].params['model.root'] + '/' + i,
    },
  }))
  await Promise.all(rows.map((_, i) => mkdir(resolve(spare, String(i)))))
  await api('/library/save', {
    kind: 'model',
    name: '多套模型',
    collection: { primary: rows.length - 1, entries: rows },
  })
  const visible = async (selector) =>
    page.waitForFunction(
      (selector) => {
        const el = document.querySelector(selector + ' button[aria-pressed=true]')
        if (!el || !el.clientWidth || !el.textContent.includes('本机管线 19')) return false
        const box = el.getBoundingClientRect(),
          bounds = el.parentElement.getBoundingClientRect()
        return (
          box.top >= bounds.top - 1 &&
          box.left >= bounds.left - 1 &&
          box.bottom <= bounds.bottom + 1 &&
          box.right <= bounds.right + 1
        )
      },
      selector,
      { timeout: 3500 },
    )
  await click('模型管理')
  await visible('.collection-choices')
  const filter = (scope) => scope.getByLabel('筛选路径组', { exact: true })
  const checks = await detail.locator('.collection-choices').evaluate((list) => {
    const items = [...list.querySelectorAll('button')]
    const original = HTMLElement.prototype.getClientRects
    let reads = 0
    HTMLElement.prototype.getClientRects = function () {
      if (this.parentElement === list) reads++
      return original.call(this)
    }
    try {
      items[0].focus()
      items[0].dispatchEvent(
        new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true }),
      )
      return { reads, next: document.activeElement === items[1] }
    } finally {
      HTMLElement.prototype.getClientRects = original
    }
  })
  assert.ok(checks.next && checks.reads <= 2, JSON.stringify(checks))
  await page.keyboard.press('End')
  assert.ok(await button('选择路径组 本机管线 19').evaluate((el) => el === document.activeElement))
  await page.keyboard.press('Home')
  await page.keyboard.press('ArrowUp')
  assert.ok(await filter(detail).evaluate((el) => el === document.activeElement))
  await filter(detail).fill('管线 17')
  await detail.getByText('当前选择仍为「本机管线 19」').waitFor()
  assert.equal(await detail.locator('.collection-choices button').count(), 1)
  const hasFocus = (node) => node.evaluate((el) => document.activeElement === el)
  const option = button('选择路径组 本机管线 17')
  await filter(detail).press('ArrowDown')
  assert.ok(await hasFocus(option))
  assert.equal(await option.getAttribute('aria-pressed'), 'false')
  await page.keyboard.press('Control+f')
  assert.ok(await hasFocus(filter(detail)))
  await page.keyboard.press('ArrowDown')
  await page.keyboard.press('Enter')
  await filter(detail).press('Escape')
  assert.equal(await button('选择路径组 本机管线 17').getAttribute('aria-pressed'), 'true')
  await click('选择路径组 本机管线 19')
  await click('编辑', detail)
  await visible('.group-list')
  await filter(form).fill('模型备用盘/16')
  assert.equal(await form.locator('.group-list button').count(), 1)
  await form.locator('.group-list button').getByText('本机管线 17').waitFor()
  await filter(form).press('ArrowDown')
  assert.ok(await hasFocus(form.locator('.group-list button')))
  await page.keyboard.press('ArrowUp')
  assert.ok(await hasFocus(filter(form)))
  await filter(form).press('Escape')
  await visible('.group-list')
  await viewport(360)
  await visible('.group-list')
  await page.keyboard.press('Escape')
  await form.waitFor({ state: 'detached' })
  await visible('.collection-choices')
  await viewport(1440)
  await visible('.collection-choices')
  console.log('PASS path search, keyboard selection and group visibility in wide and narrow menus')
}, opts)
