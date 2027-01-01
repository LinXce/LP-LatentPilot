import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { fixture, http } from './flows.mjs'
import { withPage } from './with-engine.mjs'
const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const root = (await api('/resources')).roots.find((r) => r.role === 'models').ref
  const original = { 'components.base_model': 'moss_image_base', 'model.root': root }
  const saved = await api('/library/save', { name: 'MOSS · 本地分片', kind: 'model', payload: original })
  const btn = (name) => page.getByRole('button', { name, exact: true })
  const choose = (name) => page.getByRole('radio', { name, exact: true }).check()
  const sheet = page.locator('.model-pack')
  const capture = async (name) => {
    if (process.env.LP_SHOT)
      await page.screenshot({ path: resolve(process.env.LP_SHOT, 'packing-' + name + '.png') })
  }
  const checkWidth = async () => {
    const overflow = await page
      .locator(
        '.model-work,.model-results,.model-settings,.model-bottom,.model-tool-title,.model-head,.shelf-meta',
      )
      .evaluateAll((els) =>
        els
          .filter(
            (el) =>
              el.scrollWidth > el.clientWidth + 2 || el.getBoundingClientRect().right > innerWidth + 1,
          )
          .map((el) => [el.className, el.scrollWidth, el.clientWidth]),
      )
    assert.deepEqual(overflow, [])
  }
  await btn('模型管理').click()
  await btn('量化副本').waitFor()
  await checkWidth()
  await capture('entry')
  await btn('量化副本').click()
  await sheet.getByText('INT8', { exact: true }).last().waitFor()
  await sheet.getByText(/12 个投影/).waitFor()
  assert.equal(await btn('开始量化').isEnabled(), true)
  await capture('preview')
  // An old response must not put the wrong format back after a quick switch.
  const late = Promise.withResolvers(),
    release = Promise.withResolvers()
  const route = '**/api/v1/models/preview-quantize'
  await page.route(route, async (r) => {
    if (r.request().postDataJSON().mode !== 'fp8') return r.continue()
    const response = await r.fetch()
    late.resolve()
    await release.promise
    await r.fulfill({ response })
  })
  await choose('FP8 E4M3')
  await late.promise
  await choose('INT8 ConvRot')
  await sheet.getByText(/不支持 256 列/).waitFor()
  release.resolve()
  await page.unrouteAll({ behavior: 'wait' })
  await sheet.getByText(/不支持 256 列/).waitFor()
  assert.equal(await btn('开始量化').isEnabled(), false)
  await choose('NVFP4')
  await sheet.getByText(/行数对齐 128/).waitFor()
  await sheet.getByText(/不需要开启 NVFP4 反向/).waitFor()
  assert.equal(await btn('开始量化').isEnabled(), false)
  await capture('nvfp4')
  await choose('FP8 E4M3')
  await sheet.getByText(/12 个投影/).waitFor()
  await page.evaluate(() => {
    document.documentElement.dataset.design = 'minimal'
    document.documentElement.dataset.theme = 'dark'
  })
  await capture('dark')
  for (const width of [1200, 961, 750, 550, 365]) {
    await page.setViewportSize({ width, height: 740 })
    await checkWidth()
    if (width === 550) await capture('mobile')
  }
  await page.setViewportSize({ width: 1280, height: 800 })
  assert.equal((await api('/library?kind=model')).total, 1)
  const request = page.waitForRequest(
    (r) => r.method() === 'POST' && r.url().endsWith('/api/v1/models/quantize'),
    { timeout: 10000 },
  )
  await btn('开始量化').click()
  const submit = (await request).postDataJSON()
  assert.equal(submit.mode, 'fp8')
  assert.equal(submit.id, saved.id)
  assert.ok(submit.proof)
  await btn('取消量化').waitFor()
  await btn('返回模型库').click()
  await page.getByRole('button', { name: /量化中/ }).click()
  await btn('查看副本').waitFor({ timeout: 35000 })
  await capture('saved')
  await btn('查看副本').click()
  await page.getByText('量化副本已保存').waitFor()
  const current = await api('/models/quantize')
  assert.equal(current.status, 'complete')
  assert.equal(current.total, current.done)
  assert.equal(current.matrices, 12)
  const model = await api('/library/' + current.item.id)
  assert.deepEqual((await api('/library/' + saved.id)).payload, original)
  assert.equal(model.payload['model.root'], root)
  assert.ok(model.payload['model.transformer'].endsWith('.safetensors'))
  assert.equal(model.issues.length, 0)
  await btn('量化副本').click()
  await sheet.getByText(/无需二次量化/).waitFor()
  assert.ok(await btn('开始量化').isDisabled())
  assert.equal((await api('/runs')).total, 0)
  console.log('PASS quantize preview, width guard, FP8 copy, background progress and no second conversion')
}, opts)
