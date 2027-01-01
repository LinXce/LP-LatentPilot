import assert from 'node:assert/strict'
import { readFile, mkdir, writeFile, stat, rename } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage, engine } from './with-engine.mjs'
import { fixture, http, loadNative } from './flows.mjs'

const opts = await fixture()
const dir = process.env.LP_FIXTURE
const extra = resolve(opts.home, '额外的图片')
await mkdir(extra)
await writeFile(resolve(extra, '1.txt'), 'caption')
await writeFile(resolve(extra, '1.png'), Buffer.alloc(0))
opts.args.push('--data', extra)
const base = resolve(dir, 'model')
const out = (file) => resolve(opts.home, file + '.png')
console.log('Library fixture', opts.home)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const click = (name, root = page) => button(name, root).click()
  const pick = async (kind) =>
    page
      .locator('.block.' + kind + ' header strong')
      .first()
      .click()
  const field = (key, root = page) => root.locator('[id="in-' + key + '"]')
  const form = page.locator('.entry-form')
  const sheet = page.locator('.resource-window')
  const detail = page.locator('.shelf-detail')
  const draft = async () => {
    await page.waitForTimeout(520)
    return page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  }
  const path = async (key, file) => {
    await field(key, form).click()
    await page.getByLabel('已授权的绝对路径').fill('"' + file + '"')
    await click('使用路径')
    await page.locator('.paths').waitFor({ state: 'hidden' })
  }
  const save = async (name) => {
    await form.getByLabel('名称', { exact: true }).fill(name)
    await click('保存', form)
    await form.waitFor({ state: 'hidden' })
    await detail.getByRole('heading', { name, exact: true }).waitFor()
  }
  const close = async () => {
    await page.keyboard.press('Escape')
    await sheet.waitFor({ state: 'hidden' })
  }
  const tab = (name) => sheet.getByRole('tab', { name, exact: true }).click()
  const screenshot = async (file) => page.screenshot({ path: out(file) })
  const bounds = async () => {
    const outside = await page
      .locator(
        '.resource-window, .shelf-body,.shelf-head, .shelf-detail, .entry-form, .shelf-target, .resource-window > footer',
      )
      .evaluateAll((els) =>
        els
          .filter((el) => {
            const r = el.getBoundingClientRect()
            return r.left < -1 || r.right > innerWidth + 1 || el.scrollWidth > el.clientWidth + 2
          })
          .map((el) => [el.className, el.clientWidth, el.scrollWidth]),
      )
    assert.deepEqual(outside, [])
  }
  await loadNative(page, opts.native)
  await pick('model')
  await click('全部拆分')
  await click('从模型库选用')
  await click('新建模型')
  await path('model.root', base)
  await form.getByText('分件与搜索目录').click()
  await path('model.vae', resolve(base, 'vae'))
  await click('检查本地分件', form)
  await form.getByText(/已找到本地分件/).waitFor()
  await screenshot('model-edit')
  await save('MOSS 训练底模')
  await detail.getByText('已保存到本机资源库').waitFor()
  await detail.getByText(/将替换目标的全部模型路径/).waitFor()
  await screenshot('model')
  assert.equal((await api('/library?kind=model')).items[0].accessed, null)
  const visitModel = page.waitForResponse('**/api/v1/library/visit')
  await click('填入模型路径')
  await sheet.waitFor({ state: 'hidden' })
  const visitTime = (await (await visitModel).json()).accessed
  assert.ok(visitTime)
  assert.equal((await api('/library?kind=model')).items[0].accessed, visitTime)
  const applied = await draft()
  const value = (flow, k, key) => flow.nodes.find((n) => n.kind === k).params[key]
  assert.match(value(applied, 'vae', 'model.vae'), /^@models_[0-9a-f]+\/vae$/)
  assert.ok(!JSON.stringify(applied).includes(base))
  await page.keyboard.press('Control+z')
  assert.equal(value(await draft(), 'vae', 'model.vae'), undefined)
  await page.keyboard.press('Control+y')
  await pick('subset')
  await click('从数据集库选用')
  await click('从节点保存')
  await click('检查图片与文本标签', form)
  await form.getByText(/张图片/).waitFor()
  await save('测试图集')
  await click('新建数据集')
  await path('data.directory', extra)
  await form.getByLabel('文本标签格式').selectOption('fixed')
  await form.getByRole('textbox', { name: '固定提示词', exact: true }).fill('blue lake')
  await form.getByText('读取与训练选项').click()
  await form.getByLabel('重复次数').fill('3')
  await save('追加数据')
  await page.locator('.shelf-list button').first().getByText('追加数据').waitFor()
  await detail.getByText(/只更换图片目录/).waitFor()
  await page.getByLabel('只替换目录').uncheck()
  await detail.getByText(/将替换「数据集」节点的全部设置/).waitFor()
  await screenshot('data')
  await click('应用数据集设置')
  const changed = await draft()
  assert.equal(value(changed, 'subset', 'data.repeats'), 3)
  assert.equal(value(changed, 'subset', 'data.fixed_caption'), 'blue lake')
  await page.keyboard.press('Control+z')
  await pick('dataset')
  await click('从数据集库添加')
  await detail.getByText(/保留现有顺序/).waitFor()
  await click('添加数据集', sheet)
  const extraGraph = await draft()
  assert.equal(extraGraph.nodes.filter((n) => n.kind === 'subset').length, 2)
  assert.equal(extraGraph.edges.filter((e) => e.port === 'subset').length, 2)
  // Appending focuses the new dataset. Fit before selecting its processor.
  await page.locator('button[title="适应视图 (F)"]').click()
  await pick('dataset')
  const order = page.locator('.dataset-order span')
  assert.equal(await order.count(), 2)
  assert.match(await order.last().innerText(), /额外的图片/)
  assert.equal(await order.last().getAttribute('title'), extra)
  await click('上移数据集 额外的图片')
  assert.match(await order.first().innerText(), /额外的图片/)
  await page.keyboard.press('Control+z')
  assert.match(await order.last().innerText(), /额外的图片/)
  await page.keyboard.press('Control+z')
  await pick('runtime')
  await click('拆出融合算子')
  await page.locator('.block.kernels').waitFor()
  assert.equal(await field('runtime.kernel_mode').inputValue(), 'auto')
  await field('runtime.kernel_mode').selectOption('legacy')
  await page.getByText('确定性 · 不启用', { exact: true }).waitFor()
  await screenshot('kernel')
  assert.equal(value(await draft(), 'kernels', 'runtime.kernel_mode'), 'legacy')
  console.log(
    'PASS authorized model paths, split VAE, saved subsets, append and undo, independent operator',
  )
  await click('资源库')
  await tab('工作流')
  await click('保存当前工作流')
  await save('常用方案')
  const first = await api('/library?kind=workflow')
  assert.equal(first.total, 1)
  await sheet.locator('.flow-preview').waitFor()
  await screenshot('workflow')
  await click('复制', detail)
  await save('常用副本')
  const two = await api('/library?kind=workflow')
  assert.equal(two.total, 2)
  const read = async (row) => api('/library/' + row.id)
  const copy = await read(two.items[0])
  const original = await read(first.items[0])
  assert.notEqual(original.payload.id, copy.payload.id)
  await click('重命名', detail)
  await save('备用方案')
  const download = page.waitForEvent('download')
  await click('导出', detail)
  const file = await download
  const exported = JSON.parse(await readFile(await file.path(), 'utf8'))
  assert.equal(file.suggestedFilename(), '备用方案.lpflow.json')
  assert.equal(exported.name, '备用方案')
  assert.equal(value(exported, 'kernels', 'runtime.kernel_mode'), 'legacy')
  assert.ok(!exported.nodes.some((n) => n.inactive || n.drafts))
  assert.ok(!JSON.stringify(exported).includes('qa-run-'))
  await click('移除', detail)
  await click('取消', page.locator('.shelf-confirm'))
  assert.equal((await api('/library?kind=workflow')).total, 2)
  await click('移除', detail)
  await click('确认移除')
  await detail.getByText('常用方案', { exact: true }).waitFor()
  assert.equal((await api('/library?kind=workflow')).total, 1)
  await sheet.locator('input[type=file]').setInputFiles({
    name: 'copy.lpflow.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(exported)),
  })
  await save('导入方案')
  await sheet.getByLabel('搜索工作流').fill('常用')
  await detail.getByText('常用方案', { exact: true }).waitFor()
  await click('用当前画布更新')
  await click('确认更新', form)
  await form.waitFor({ state: 'hidden' })
  await detail.getByText('常用方案', { exact: true }).waitFor()
  assert.equal((await read(original)).revision, 2)
  await tab('数据集')
  await detail.getByText('追加数据', { exact: true }).waitFor()
  // The folder belongs to this one temporary test home.
  await rename(extra, extra + '-moved')
  await click('刷新资源库')
  await detail.getByText(/重新绑定/).waitFor()
  assert.ok(await sheet.locator('footer .primary').first().isDisabled())
  await rename(extra + '-moved', extra)
  await click('刷新资源库')
  await detail.getByText('追加数据', { exact: true }).waitFor()
  const destination = sheet.locator('.shelf-target select')
  await destination.selectOption('dataset')
  await click('刷新资源库')
  await detail.getByText('追加数据', { exact: true }).waitFor()
  assert.equal(await destination.inputValue(), 'dataset')
  await click('移除', detail)
  await click('确认移除')
  await detail.getByText('测试图集', { exact: true }).waitFor()
  assert.ok((await stat(resolve(extra, '1.png'))).isFile())
  await tab('模型')
  await detail.getByText('MOSS 训练底模', { exact: true }).waitFor()
  await click('编辑', detail)
  await form.getByLabel('名称', { exact: true }).fill('其他窗口改过')
  const model = await read((await api('/library?kind=model')).items[0])
  await api('/library/save', { ...model, name: '新名称' })
  await click('保存', form)
  await form.getByText(/其他窗口/).waitFor()
  await click('取消', form)
  await click('放弃更改')
  // The visible selection is also stale. Refuse to apply it even after the edit was canceled.
  await click('填入模型路径')
  await detail.getByText(/条目或本机路径已更改/).waitFor()
  await click('刷新资源库')
  await detail.getByText('新名称', { exact: true }).waitFor()
  for (const [width, height] of [
    [900, 720],
    [680, 750],
    [375, 740],
    [320, 690],
    [720, 405],
  ]) {
    await page.setViewportSize({ width, height })
    await bounds()
    if (width === 375) await screenshot('mobile')
  }
  await page.setViewportSize({ width: 1440, height: 900 })
  await close()
  await click('设置')
  await click('深色主题')
  await click('关闭')
  await page.locator('.flowname').click()
  await click('空白工作流')
  assert.equal((await draft()).nodes.length, 0)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await page.locator('.flowname').click()
  await page.locator('.file-menu').getByRole('button', { name: '工作流管理', exact: true }).click()
  await detail.getByText('常用方案', { exact: true }).waitFor()
  await screenshot('dark')
  await click('打开工作流', sheet)
  await sheet.waitFor({ state: 'hidden' })
  const again = await draft()
  assert.equal(again.name, '常用方案')
  assert.equal(value(again, 'kernels', 'runtime.kernel_mode'), 'legacy')
  assert.equal(value(again, 'vae', 'model.vae'), value(applied, 'vae', 'model.vae'))
  console.log(
    'PASS persisted workflows, copy, rename, import, update conflict, search, expiry, reload and themes',
  )
  await page.locator('.topbar .primary').click()
  await page.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 90000 })
  assert.equal(await page.locator('.check-tag.failed').count(), 0, await page.locator('.check').innerText())
  await click('原生 TOML')
  const native = await page.locator('.check pre').innerText()
  assert.match(native, /kernel_mode = "legacy"/)
  assert.match(native, /vae = /)
  await click('排队运行')
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const run = await api('/runs/' + id)
  assert.equal(run.status, 'succeeded', run.error)
  const snapshot = await api('/runs/' + id + '/snapshot')
  const cfg = JSON.parse(await readFile(resolve(run.directory, 'resolved.json'), 'utf8')).config
  assert.equal(snapshot.native.trim(), native.trim())
  for (const key of ['model', 'data', 'runtime']) assert.deepEqual(cfg[key], snapshot.config[key])
  assert.equal(cfg.runtime.kernel_mode, 'legacy')
  assert.equal(resolve(cfg.model.vae), resolve(base, 'vae'))
  assert.equal(resolve(cfg.data.directory), resolve(dir, 'data'))
  assert.equal(cfg.runtime.compute_mode, 'deterministic')
  console.log('PASS named workflow -> check -> snapshot -> real CPU training', id)
}, opts)
// A saved library is bound to LP-Trainer's home. It must survive a fresh service session.
const reopened = await engine({ home: opts.home, apiOnly: true })
try {
  const { api } = await http(reopened)
  for (const [kind, count] of [
    ['model', 1],
    ['dataset', 1],
    ['workflow', 2],
  ]) {
    const page = await api('/library?kind=' + kind)
    assert.equal(page.total, count)
    const record = await api('/library/' + page.items[0].id)
    assert.deepEqual(record.issues, [])
  }
  console.log('PASS library persistence after service restart on a new port')
} finally {
  await reopened.stop()
}
