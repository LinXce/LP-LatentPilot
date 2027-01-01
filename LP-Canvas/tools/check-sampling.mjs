import assert from 'node:assert/strict'
import { readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, http, waitUntil } from './flows.mjs'
const opts = await fixture()
console.log('sampling', opts.home)
const output = resolve(opts.home, 'output')
// Single-layer files deliberately do not match the full training layout.
// The two adapters have different names, algorithms, layers and ranks.
async function weight(name, definitions) {
  const tensors = {}
  const buffers = []
  let offset = 0
  for (const [key, shape] of Object.entries(definitions)) {
    const bytes = Buffer.alloc(shape.reduce((a, b) => a * b, 1) * 4)
    for (let n = 0; n < bytes.length; n += 4) bytes.writeFloatLE(Math.sin(n + offset) * 0.22, n)
    tensors[key] = { dtype: 'F32', shape, data_offsets: [offset, offset + bytes.length] }
    offset += bytes.length
    buffers.push(bytes)
  }
  const desc = JSON.stringify(tensors)
  const header = Buffer.from(desc.padEnd(Math.ceil(desc.length / 8) * 8))
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(header.length))
  const file = Buffer.concat([length, header, ...buffers])
  await writeFile(resolve(output, name), file)
  return file
}
const a = '青山-LoRA.safetensors',
  b = '天文台-LoKr.safetensors'
const original = await weight(a, {
  'base_model.model.layers.0.proj.q.lora_A.weight': [3, 32],
  'base_model.model.layers.0.proj.q.lora_B.weight': [32, 3],
})
await weight(b, { 'layers.1.proj.k.lokr_w1': [4, 4], 'layers.1.proj.k.lokr_w2': [8, 8] })
const bad = '错误结构.safetensors'
await weight(bad, {
  'layers.0.proj.q.lora_down.weight': [2, 33],
  'layers.0.proj.q.lora_up.weight': [32, 2],
})
let saved
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, ctx = page) => ctx.getByRole('button', { name, exact: true })
  const nav = page.locator('.nav-rail')
  const task = page.locator('.sampling-task')
  const field = (name) => task.getByLabel(name, { exact: true })
  const tab = (name) => page.getByRole('tab', { name, exact: true })
  const fill = async (name, value) => field(name).fill(String(value))
  const calls = []
  page.on('request', (r) => calls.push(r.method() + ' ' + r.url().split('/api/v1').at(-1)))
  assert.equal((await api('/runs')).total, 0)
  await button('生图采样', nav).click()
  await button('前往模型管理添加底模').waitFor()
  assert.equal(await page.locator('.trial-picker,dialog[open]').count(), 0)
  assert.equal(
    calls.some((line) => line.includes('sampling=true')),
    false,
  )
  const roots = (await api('/resources')).roots
  const root = roots.find((r) => r.role === 'models')
  const out = roots.find((r) => r.role === 'output')
  const params = { 'components.base_model': 'moss_image_base', 'model.root': root.ref }
  const entry = await api('/library/save', {
    name: '独立生成',
    kind: 'model',
    collection: {
      primary: 0,
      entries: [
        { name: '目录', params },
        { name: '分件', params: { ...params, 'model.vae': root.ref + '/vae' } },
      ],
    },
  })
  await button('前往模型管理添加底模').click()
  await button('选择路径组 分件').click()
  const desktop = page.viewportSize()
  // Auto-collapsing the rail must not shrink the library to a sliver during resize.
  await page.setViewportSize({ width: 320, height: 720 })
  const libraryPanel = page.locator('.resource-window.inline-window')
  assert.ok((await libraryPanel.boundingBox()).width >= 260)
  const action = await button('用此模型采样').boundingBox()
  assert.ok(action.x >= 0 && action.x + action.width <= 320)
  await button('用此模型采样').click()
  await page.setViewportSize(desktop)
  await field('选择路径组').waitFor()
  assert.equal(await field('选择底模').inputValue(), entry.id)
  assert.equal(await field('选择路径组').inputValue(), '1')
  await field('选择路径组').selectOption('0')
  await field('选择路径组').selectOption('1')
  const reload = page.waitForResponse((r) => r.url().endsWith('/library/' + entry.id))
  await button('刷新模型库').click()
  await reload
  await page.waitForSelector('select[aria-label="选择路径组"]:enabled')
  assert.equal(await field('选择路径组').inputValue(), '1')
  await button('3:4').click()
  assert.equal(await field('宽度 1').inputValue(), '768')
  await button('交换宽高').click()
  assert.equal(await field('宽度 1').inputValue(), '1024')
  assert.equal(await field('高度 1').inputValue(), '768')
  await button('切换三分线').click()
  await task.locator('.thirds').waitFor()
  await field('采样设备').selectOption('cpu')
  await fill('正向提示词', 'blue')
  await fill('负向提示词', 'red')
  await fill('宽度 1', 80)
  await fill('高度 1', 64)
  await fill('采样步数', 2)
  await fill('种子', 77)
  await button('设置', nav).click()
  await button('返回生图采样').click()
  await field('选择路径组').waitFor()
  assert.equal(await field('正向提示词').inputValue(), 'blue')
  assert.equal(
    calls.some((r) => r.startsWith('POST /sampling')),
    false,
  )
  const preview = async (count) => {
    const response = page.waitForResponse((r) => r.url().endsWith('/api/v1/sampling/preview'))
    await button('核对出图数量').click()
    const quote = await (await response).json()
    assert.equal(quote.count, count, JSON.stringify(quote))
    await button('确认生成 ' + count + ' 张').waitFor()
    return quote
  }
  const launch = async (n) => {
    const response = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/sampling') && r.request().method() === 'POST',
    )
    await button('确认生成 ' + n + ' 张').click()
    const res = await response
    const job = await res.json()
    assert.equal(res.status(), 202, JSON.stringify(job))
    return job
  }
  const done = (id) =>
    waitUntil(async () => {
      const final = await api('/sampling/' + id)
      if (final.phase === 'failed') throw Error(final.error)
      return final.phase === 'complete' && final
    })
  const plain = await preview(1)
  assert.equal(plain.source.group, '分件')
  assert.deepEqual(plain.source.weights, {})
  const job = await launch(1)
  const result = await done(job.id)
  assert.equal(result.run, '')
  assert.equal(result.plan.device, 'cpu')
  assert.equal(result.images.length, 1)
  assert.equal(result.images[0].width, 80)
  assert.equal(result.images[0].height, 64)
  assert.equal(result.images[0].seed, 77)
  const picture = task.locator('.single-image img')
  await picture.waitFor()
  await page.waitForFunction(() => document.querySelector('.single-image img')?.naturalWidth === 80)
  // Comparing raw displayed pixels avoids a false difference caused by PNG metadata.
  const pixels = (images) =>
    images.evaluateAll(async (list) =>
      Promise.all(
        list.map(async (image) => {
          await image.decode()
          const canvas = document.createElement('canvas')
          canvas.width = image.naturalWidth
          canvas.height = image.naturalHeight
          const context = canvas.getContext('2d')
          context.drawImage(image, 0, 0)
          return context.getImageData(0, 0, canvas.width, canvas.height).data.join(',')
        }),
      ),
    )
  const [plainPixels] = await pixels(picture)
  await button('继续采样').click()
  const pick = async (label, name) => {
    await button(label, task).click()
    const modal = page.locator('dialog.paths')
    await modal.locator('.browse').filter({ hasText: 'output' }).first().click()
    await button(name, modal).click()
    await modal.waitFor({ state: 'detached' })
  }
  await pick('选择本地权重', bad)
  await button('核对出图数量').click()
  await task.getByRole('alert').filter({ hasText: '不兼容' }).waitFor()
  assert.equal(calls.filter((r) => r === 'POST /sampling').length, 1)
  await button('更换权重 1', task).click()
  const browser = page.locator('dialog.paths')
  const absolute = browser.getByLabel('已授权的绝对路径')
  await absolute.fill(resolve(opts.home, 'outside.safetensors'))
  await button('使用路径', browser).click()
  await browser.getByRole('alert').waitFor()
  await absolute.fill('"' + resolve(output, a) + '"')
  await button('使用路径', browser).click()
  await browser.waitFor({ state: 'detached' })
  assert.equal(await task.getByRole('alert').count(), 0)
  assert.match(await task.locator('.local-file').innerText(), /青山-LoRA/)
  await fill('权重强度', '0.75')
  const one = await preview(1)
  assert.equal(Object.values(one.source.weights)[0].adapter, 'lora')
  await button('返回修改').click()
  await tab('权重对比').click()
  await pick('添加权重', b)
  await pick('添加权重', b)
  await task.getByText('已选择这份权重').waitFor()
  assert.equal(await task.locator('.local-file').count(), 2)
  await button('移除权重 2').click()
  await pick('添加权重', b)
  await button('滑块三档').click()
  assert.ok(await task.getByLabel('包含底模对照').isChecked())
  assert.equal(await task.getByLabel('权重强度').inputValue(), '-1, 1')
  await fill('权重强度', '0.6,1')
  await button('添加提示词').click()
  await fill('对比提示词 2', 'blue sky')
  await fill('宽度 2', 64)
  await fill('高度 2', 80)
  await preview(10)
  await button('预览提示词 2 的画幅').click()
  assert.match(await task.locator('.dimensions').innerText(), /64 × 80/)
  assert.equal(await task.locator('.presets').count(), 0)
  await button('返回修改').click()
  await button('移除提示词 2').click()
  const review = await preview(5)
  assert.deepEqual(
    Object.values(review.source.weights).map((w) => w.adapter),
    ['lora', 'lokr'],
  )
  const plan = {
    model: { id: entry.id, revision: entry.revision, group: 1 },
    device: 'cpu',
    assets: [out.ref + '/' + a, out.ref + '/' + b],
    strengths: [0.6, 1],
    baseline: true,
    sample: {
      seed: 77,
      guidance: 3,
      steps: 2,
      negative_prompt: 'red',
      prompts: [{ prompt: 'blue', width: 80, height: 64 }],
    },
  }
  await api('/sampling', { plan: { ...plan, strengths: [0.5, 1] }, confirm: review.confirm }, 409)
  await api('/sampling/preview', { ...plan, assets: [resolve(output, a)] }, 422)
  const matrix = await launch(5)
  assert.deepEqual(matrix.plan, plan)
  await button('后台继续').click()
  const count = calls.length
  const report = await done(matrix.id)
  assert.equal(
    calls.slice(count).some((r) => r.includes('progress=true')),
    false,
  )
  assert.equal(report.images.length, 5)
  assert.equal(
    report.images.every((r) => r.seed === 77),
    true,
  )
  await button('生图采样', nav).click()
  await task.locator('.trial-matrix').waitFor()
  assert.equal(await task.locator('.trial-matrix tbody tr').count(), 2)
  assert.match(await task.locator('.trial-matrix').innerText(), /青山-LoRA/)
  assert.match(await task.locator('.trial-matrix').innerText(), /天文台-LoKr/)
  const drawn = task.locator('.trial-grid article img')
  await drawn.nth(4).waitFor()
  const rows = await pixels(drawn)
  assert.ok(rows[0] === plainPixels, 'The base row should match standalone generation with the same seed')
  assert.equal(new Set(rows).size, 5, 'Each weight and strength should change the test image')
  await task.locator('.trial-matrix button.mark').first().click()
  await button('已标记 1').waitFor()
  assert.equal((await api('/runs')).total, 0)
  assert.equal((await api('/sampling')).recent.length, 2)
  assert.deepEqual(await readFile(resolve(output, a)), original)
  saved = matrix.id
  console.log(
    'PASS no training history, grouped model, dimensions, pure base, invalid adapter, mixed matrix, manual launch only',
  )
}, opts)
await withPage(async (page, server) => {
  const { api } = await http(server)
  await page.locator('.nav-rail').getByRole('button', { name: '生图采样', exact: true }).click()
  await page.getByLabel('生成记录', { exact: true }).selectOption(saved)
  await page.locator('.trial-matrix').waitFor()
  await page.getByRole('button', { name: '已标记 1', exact: true }).waitFor()
  assert.equal((await api('/runs')).total, 0)
  assert.equal((await api('/sampling/' + saved)).phase, 'complete')
  console.log('PASS local report, matrix and star survive service restart with no training rows')
}, opts)
