import { withPage } from './with-engine.mjs'
import { fixture, http, submitNative } from './flows.mjs'
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { readFile, writeFile } from 'node:fs/promises'
const opts = await fixture()
const output = resolve(opts.home, 'output')
const prefix = 'base_model.model.blocks.0.self_attn.q_proj'
const encoded = JSON.stringify({
  __metadata__: { base_model: 'anima' },
  [prefix + '.lora_A.weight']: { dtype: 'F16', shape: [2, 2048], data_offsets: [0, 8192] },
  [prefix + '.lora_B.weight']: { dtype: 'F16', shape: [2048, 2], data_offsets: [8192, 16384] },
  [prefix + '.alpha']: { dtype: 'F32', shape: [], data_offsets: [16384, 16388] },
})
const header = Buffer.from(encoded.padEnd(Math.ceil(encoded.length / 8) * 8))
const size = Buffer.alloc(8),
  values = Buffer.alloc(16388, 0x32)
size.writeBigUInt64LE(BigInt(header.length))
values.writeFloatLE(1, 16384)
const input = Buffer.concat([size, header, values])
const file = resolve(output, 'probe.safetensors')
await writeFile(file, input)
await withPage(async (page, server) => {
  const { api } = await http(server)
  let downloads = 0
  page.on('download', () => downloads++)
  const button = (name, ctx = page) => ctx.getByRole('button', { name, exact: true })
  const modal = page.locator('dialog.weight-inspector')
  const dialog = page.locator('dialog.weight-convert')
  const paths = page.locator('dialog.paths')
  const report = modal.locator('.weight-report')
  const roots = (await api('/resources')).roots
  const root = roots.find((r) => r.role === 'models')
  await api('/library/save', {
    kind: 'model',
    name: '本机测试',
    payload: { 'components.base_model': 'moss_image_base', 'model.root': root.ref },
  })
  await button('模型管理').click()
  await button('检查权重').click()
  await button('选择待检查权重', modal).click()
  await paths.locator('.browse').filter({ hasText: 'output' }).first().click()
  await button('probe.safetensors', paths).click()
  async function inspect(status) {
    await button('开始检查', modal).click()
    await modal.locator('[data-status="' + status + '"]').waitFor()
  }
  await inspect('review')
  assert.match(await report.innerText(), /Anima/i)
  assert.match(await report.innerText(), /FP16/)
  await modal.getByLabel('搜索权重层').fill('no-such-layer')
  await report.locator('.empty').waitFor()
  await modal.getByLabel('搜索权重层').fill('q_proj')
  await modal.getByLabel('仅看待核对').check()
  assert.equal(await report.locator('tbody tr').count(), 1)
  await modal.locator('select#inspection-model').selectOption('moss_image_base')
  await inspect('incompatible')
  assert.equal(await button('转换并另存', modal).count(), 0)
  await modal.locator('select#inspection-model').selectOption('local')
  await inspect('incompatible')
  assert.match(await report.innerText(), /本地 DiT/)
  await modal.locator('select#inspection-model').selectOption('auto')
  await inspect('review')
  await button('转换并另存', modal).click()
  await button('选择转换目标目录', dialog).click()
  await paths.locator('.use-root').first().click()
  await dialog.getByLabel('新文件名').fill('probe')
  await button('确认另存', dialog).click()
  await dialog.getByText(/同名/).waitFor()
  await dialog.getByLabel('新文件名').fill('converted.safetensors')
  await button('确认另存', dialog).click()
  await dialog.getByText(/已另存并核验/).waitFor()
  const converted = await readFile(resolve(output, 'converted.safetensors'))
  assert.deepEqual(converted.subarray(8 + Number(converted.readBigUInt64LE())), values)
  assert.deepEqual(await readFile(file), input)
  await button('完成', dialog).click()
  await button('关闭', modal).click()
  await button('训练画布').click()
  await submitNative(page, opts.native)
  await page.locator('.run-body[data-status=succeeded]').waitFor({ timeout: 120000 })
  await button('产物').click()
  await page.locator('[title^="检查权重 · "]').first().click()
  await modal.locator('.weight-report[data-status=match]').waitFor()
  assert.match(await report.innerText(), /按原参数初始化 · 通过/)
  await button('关闭', modal).click()
  await button('用此权重初始化').first().click()
  await page.locator('.branch-info').filter({ hasText: '来源' }).waitFor()
  await page.locator('.block.weights header').first().click()
  await button('检查权重').click()
  await modal.locator('.weight-report[data-status=match]').waitFor()
  assert.equal(await modal.locator('#inspection-model').inputValue(), 'local')
  assert.match(await report.innerText(), /本地 DiT/)
  await button('关闭', modal).click()
  assert.equal((await api('/runs')).total, 1)
  assert.equal(downloads, 0)
  console.log(
    'PASS external LoRA, incompatible model, key conversion and original bytes, real task and initialization',
  )
}, opts)
