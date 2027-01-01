import assert from 'node:assert/strict'
import { cp, mkdir, rename, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
const bundle = resolve(opts.home, '便携整合包'),
  app = resolve(bundle, 'ComfyUI'),
  next = resolve(opts.home, '新硬盘')
const external = resolve(opts.home, '共享分件')
await mkdir(app, { recursive: true })
await mkdir(next)
await cp(resolve(process.env.LP_FIXTURE, 'model'), resolve(app, 'models'), { recursive: true })
await mkdir(external)
await rename(resolve(app, 'models', 'vae'), resolve(external, 'vae'))
await writeFile(
  resolve(app, 'extra_model_paths.yaml'),
  'share:\n  base_path: ../../共享分件\n  vae: .\n  custom_nodes: disabled\n',
)
opts.args.push('--models', bundle, '--models', external, '--models', next)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const sheet = page.locator('.resource-window')
  const button = (name) => page.getByRole('button', { name, exact: true })
  const click = (name) => button(name).click()
  const capture = async (name) =>
    page.screenshot({ path: resolve(process.env.LP_SHOT || opts.home, 'models-' + name + '.png') })
  const bounds = async () => {
    const overflow = await page
      .locator(
        '.model-entry,.model-work,.model-settings,.model-results,.model-bottom,.model-row,.model-tool-title,.model-head',
      )
      .evaluateAll((rows) =>
        rows
          .filter(
            (r) => r.scrollWidth > r.clientWidth + 2 || r.getBoundingClientRect().right > innerWidth + 1,
          )
          .map((r) => [r.className, r.scrollWidth, r.clientWidth]),
      )
    assert.deepEqual(overflow, [])
    const footer = page.locator('.model-bottom')
    if (await footer.count())
      assert.ok(await footer.evaluate((el) => el.getBoundingClientRect().bottom <= innerHeight + 1))
  }
  await click('模型管理')
  await button('扫描本地模型').waitFor()
  await bounds()
  await capture('empty')
  await click('手动添加模型')
  await page.locator('.entry-form').waitFor()
  await page.keyboard.press('Escape')
  await page.locator('.entry-form').waitFor({ state: 'detached' })
  await click('导入 ComfyUI 模型')
  await page.locator('.model-roots label').filter({ hasText: '便携整合包' }).locator('input').check()
  await sheet.getByText(/外部模型路径 · 1/).waitFor()
  assert.equal(await page.locator('.model-settings input:checked').count(), 2)
  await click('扫描本地文件')
  const row = page.locator('.model-match').filter({ hasText: 'MOSS-Image Base' }).first()
  await row.getByText('分件完整').waitFor()
  await row.locator('input').check()
  await bounds()
  await capture('comfy')
  await click('添加所选底模')
  await sheet.getByText(/已添加 1 个模型/).waitFor()
  await capture('library')
  const record = (await api('/library?kind=model')).items[0]
  const model = await api('/library/' + record.id)
  assert.equal(model.issues.length, 0)
  const flow = {
    id: 'scan',
    name: '原工作流',
    target: '',
    revision: 1,
    format: 1,
    edges: [],
    nodes: [{ id: 'source', version: 1, kind: 'model', params: model.payload, x: 0, y: 0 }],
  }
  const saved = await api('/library/save', { name: '训练样例', kind: 'workflow', payload: flow })
  const original = await api('/library/' + saved.id)
  await click('扫描本地模型')
  for (const name of ['便携整合包', '共享分件'])
    await page.locator('.model-roots label').filter({ hasText: name }).locator('input').check()
  await click('扫描本地文件')
  await row.getByText('分件完整').waitFor()
  await click('返回模型库')
  await rename(bundle, resolve(next, '便携整合包'))
  await click('修复路径')
  await sheet.getByText(/影响工作流.*训练样例/).waitFor()
  await button('选择新位置的上级目录').click()
  await page.getByLabel('已授权的绝对路径').fill(next)
  await click('使用路径')
  await click('匹配失效路径')
  await click('预览修复')
  await button('确认修复').waitFor()
  await capture('repair')
  await click('确认修复')
  await sheet.getByText(/已修复 1 条模型路径/).waitFor()
  assert.deepEqual((await api('/library/' + saved.id)).payload, original.payload)
  assert.deepEqual((await api('/library/' + record.id)).issues, [])
  await click('下载模型')
  await page.getByText(/环境处于离线模式/).waitFor()
  assert.equal(await button('开始下载').isDisabled(), true)
  await button('W4A8 GPTQ').click()
  await sheet.getByText(/环境处于离线模式/).waitFor()
  await capture('download')
  await bounds()
  await page.getByLabel('下载源', { exact: true }).selectOption('ms')
  await page.getByLabel('下载底模', { exact: true }).selectOption('anima')
  await page.getByText(/Anima 下载清单提供 BF16 主干/).waitFor()
  assert.equal(await button('INT8 ConvRot').count(), 0)
  await page.getByLabel('下载底模', { exact: true }).selectOption('krea2')
  await page.getByText(/请选择已获授权的本地主模型/).waitFor()
  await page.evaluate(() => {
    document.documentElement.dataset.design = 'minimal'
    document.documentElement.dataset.theme = 'dark'
  })
  await capture('dark')
  await page.setViewportSize({ width: 390, height: 760 })
  await bounds()
  await capture('narrow')
  await click('返回模型库')
  await bounds()
  await capture('phone')
  await page.setViewportSize({ width: 1152, height: 820 })
  // Keep browser CI offline. The service tests cover payload verification and the byte stream.
  let active = { status: 'idle' }
  await page.route('**/api/v1/models/preview-download', async (route) => {
    const response = await route.fetch()
    assert.equal(response.status(), 200)
    await route.fulfill({
      response,
      json: { ...(await response.json()), offline: false, free: 50 * 2 ** 30 },
    })
  })
  await page.route('**/api/v1/models/download', async (route) => {
    if (route.request().method() === 'POST') {
      const body = route.request().postDataJSON()
      assert.ok(body.proof)
      assert.equal(body.parts.transformer, 'int8')
      assert.equal(body.parts.text_encoder, 'w4a8')
      active = {
        status: 'running',
        request: body,
        name: 'MOSS-Image Base',
        phase: 'download',
        done: 20,
        total: 100,
        job: 'transfer',
        file: 'part.safetensors',
        source: 'ms',
        speed: 2048,
        rates: [
          { source: 'ms', rate: 2048 },
          { source: 'hf', rate: 1024 },
          { source: 'mirror', rate: 0, error: 'timeout' },
        ],
      }
    }
    await route.fulfill({ json: active })
  })
  await page.route('**/api/v1/models/pause', async (route) => {
    assert.equal(route.request().postDataJSON().job, 'transfer')
    active = { ...active, status: 'paused' }
    await route.fulfill({ json: active })
  })
  await click('下载模型')
  await click('W4A8 GPTQ')
  await click('开始下载')
  await button('暂停下载').waitFor()
  await capture('progress')
  await click('返回模型库')
  await sheet.getByText('下载中 20%').waitFor()
  await click('下载模型')
  await click('暂停下载')
  await click('检查并续传')
  await click('开始下载')
  await button('暂停下载').waitFor()
  await click('返回模型库')
  await sheet.getByText('下载中 20%').waitFor()
  active = {
    ...active,
    status: 'complete',
    done: 100,
    item: { id: record.id, name: record.name, created: false },
  }
  await sheet.getByText(/模型已就绪/).waitFor()
  await click('下载模型')
  await button('开始下载').waitFor()
  await click('返回模型库')
  console.log(
    'PASS multi-directory import, scoped YAML, workflow repair, offline choices, small screens and background transfer controls',
  )
}, opts)
