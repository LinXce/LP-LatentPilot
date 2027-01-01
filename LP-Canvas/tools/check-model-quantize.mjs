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
  await choose('W6A8 ConvRot')
  await sheet.getByText(/每 16 列独立选择比例/).waitFor()
  await sheet.getByText(/不支持 256 列/).waitFor()
  assert.equal(await btn('开始量化').isEnabled(), false)
  await checkWidth()
  await capture('w6a8')
  await choose('NVFP4')
  await sheet.getByText(/行数对齐 128/).waitFor()
  await sheet.getByText(/不需要开启 NVFP4 反向/).waitFor()
  assert.equal(await btn('开始量化').isEnabled(), false)
  await capture('nvfp4')
  const switchTo = (name) => sheet.getByRole('button', { name, exact: true }).click()
  await switchTo('文本编码器')
  await sheet.getByText(/7 个投影/).waitFor()
  assert.equal(await sheet.getByRole('radio', { name: 'NVFP4' }).count(), 0)
  assert.equal(await sheet.getByRole('radio', { name: 'W6A8 ConvRot' }).count(), 1)
  assert.ok(await sheet.getByRole('radio', { name: 'INT8', exact: true }).isChecked())
  assert.match(await sheet.locator('.pack-path').innerText(), /text_encoder/)
  await checkWidth()
  await capture('text')
  await switchTo('底模主干')
  await sheet.getByText(/12 个投影/).waitFor()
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
  await switchTo('文本编码器')
  await sheet.getByText(/7 个投影/).waitFor()
  await page.setViewportSize({ width: 365, height: 740 })
  await checkWidth()
  await page.setViewportSize({ width: 1220, height: 810 })
  const submitText = page.waitForRequest(
    (r) => r.method() === 'POST' && r.url().endsWith('/api/v1/models/quantize'),
  )
  await btn('开始量化').click()
  const textRequest = (await submitText).postDataJSON()
  assert.equal(textRequest.component, 'text_encoder')
  assert.equal(textRequest.id, model.id)
  await btn('查看副本').waitFor({ timeout: 35000 })
  const latest = await api('/models/quantize')
  assert.equal(latest.status, 'complete')
  assert.equal(latest.matrices, 7)
  const combined = await api('/library/' + latest.item.id)
  assert.equal(combined.payload['model.transformer'], model.payload['model.transformer'])
  assert.ok(combined.payload['model.text_encoder'].endsWith('.safetensors'))
  assert.deepEqual((await api('/library/' + model.id)).payload, model.payload)
  assert.deepEqual((await api('/library/' + saved.id)).payload, original)
  assert.equal((await api('/runs')).total, 0)
  console.log(
    'PASS quantize preview, width guard, separate text encoder, combined copy and no second conversion',
  )
}, opts)
