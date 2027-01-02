import assert from 'node:assert/strict'
import { copyFile, mkdir, readdir, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
// Use only the generated CPU fixture. Never write labels into the input folder.
const images = resolve(process.env.LP_FIXTURE, 'data')
const data = resolve(opts.home, 'variants')
await mkdir(data)
for (const name of await readdir(images)) {
  if (!name.endsWith('.png')) continue
  await copyFile(resolve(images, name), resolve(data, name))
  await writeFile(
    resolve(data, name.replace(/\.png$/, '.json')),
    JSON.stringify({ long: 'red blue', medium: 'blue', short: 'red' }),
  )
}
opts.args[opts.args.indexOf('--data') + 1] = data
const native = opts.native.replace(
  'directory = "data"',
  'directory = "' + data.replaceAll('\\', '/') + '"\ncaption_format = "variants"',
)

await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const dialog = page.locator('dialog.check')
  const panel = page.locator('.training-panel')
  const search = panel.getByLabel('搜索训练参数', { exact: true })
  const field = async (k, selector) => {
    await search.fill(k)
    const el = panel.locator('[data-parameter="' + k + '"] ' + selector).first()
    await el.waitFor()
    return el
  }
  const toggle = async (k) => {
    const el = await field(k, '[role=switch]')
    assert.equal(await el.isChecked(), false, k)
    await el.check()
    assert.equal(await el.isChecked(), true, k)
  }
  const preflight = async () => {
    await button('返回画布', panel).click()
    await button('预检').click()
    await dialog.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 30000 })
    assert.equal(await dialog.locator('.check-tag.failed').count(), 0, await dialog.innerText())
    await button('原生 TOML', dialog).click()
    return dialog.locator('pre').innerText()
  }
  await loadNative(page, native)
  await button('展开训练面板').click()
  const storage = await field('runtime.base_storage', 'select')
  await storage.selectOption('nf4')
  const mode = await field('training.moss_clean_end', 'select')
  assert.equal(await mode.inputValue(), 'off')
  await mode.selectOption('adaptive')
  await toggle('training.moss_loss_by_noise')
  const interval = await field('training.moss_residual_interval', 'input')
  await interval.fill('2')
  await interval.blur()
  await toggle('runtime.moss_fp32_residual')
  await toggle('runtime.moss_residual_rotation')
  const config = await preflight()
  for (const item of [
    'device = "cpu"',
    'base_storage = "nf4"',
    'caption_format = "variants"',
    'moss_clean_end = "adaptive"',
    'moss_loss_by_noise = true',
    'moss_residual_interval = 2',
    'moss_fp32_residual = true',
    'moss_residual_rotation = true',
  ])
    assert.ok(config.includes(item), item)
  await button('排队运行', dialog).click()
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 90000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.native.trim(), config.trim())
  assert.equal(snapshot.config.data.caption_extension, '.json')
  assert.equal(snapshot.config.runtime.async_activation_offload, false)
  assert.equal(snapshot.config.runtime.moss_flash_varlen, false)
  assert.ok(row.progress.moss_clean_share > 0)
  assert.ok(row.progress.moss_residual_ratio >= 1)
  assert.ok(Object.keys(row.progress).some((k) => k.startsWith('moss_loss_q')))
  const body = page.locator('.run-body')
  await button('指标', page.locator('.run-head')).click()
  const metric = body.getByLabel('曲线指标', { exact: true })
  const choose = async (name) => {
    await metric.click()
    await page.getByRole('option', { name }).first().click()
    const graph = body.locator('.spark svg[aria-label]').first()
    await graph.hover()
    return body.locator('.spark .readout').first()
  }
  await (await choose(/损失 · .*σ/)).filter({ hasText: /样本数 [1-9]/ }).waitFor()
  await (await choose(/残差峰值 .*RMS/)).filter({ hasText: /层 \d+ · 通道 \d+/ }).waitFor()
  await body.getByText(/最近诊断 · 第 \d+ 层/).waitFor()
  await choose(/低噪声目标占比/)
  console.log('PASS MOSS caption variants, NF4, Clean-end and residual diagnostics in the actual CPU queue')
  const cuda = native
    .replace('precision = "fp32"', 'precision = "bf16"\nbatch_size = 2\ngradient_checkpointing = true')
    .replace('device = "cpu"', 'device = "cuda"\ncompute_mode = "fast_bf16"\nactivation_offload = true')
  await loadNative(page, cuda)
  await button('展开训练面板').click()
  await toggle('runtime.async_activation_offload')
  await toggle('runtime.moss_flash_varlen')
  const gpu = await preflight()
  for (const key of ['async_activation_offload', 'moss_flash_varlen'])
    assert.ok(gpu.includes(key + ' = true'), key)
  await button('返回画布', dialog).click()
  const accelerated = cuda
    .replace('max_steps = 4', 'max_steps = 12\noptimizer = "muon"')
    .replace('batch_size = 2', 'batch_size = 1')
    .replace('fast_bf16', 'fast_int8')
    .replace('activation_offload = true', 'base_storage = "int8"')
  await loadNative(page, accelerated)
  await button('展开训练面板').click()
  const clean = await field('training.moss_clean_end', 'select')
  assert.equal(await clean.inputValue(), 'off')
  await clean.selectOption('cycle')
  await (await field('training.schedule', 'select')).selectOption('dual_cosine')
  const flags = [
    'moss_flash_varlen',
    'moss_frozen_ffn',
    'moss_gate_gradient',
    'moss_residual_fusion',
    'moss_tile_order',
    'moss_single_attention',
  ]
  for (const key of flags) await toggle('runtime.' + key)
  const caches = await field('runtime.moss_cache_policy', 'select')
  assert.equal(await caches.inputValue(), 'legacy')
  await caches.selectOption('cost')
  const tuned = await preflight()
  for (const key of flags) assert.ok(tuned.includes(key + ' = true'), key)
  assert.ok(tuned.includes('moss_cache_policy = "cost"'))
  assert.ok(tuned.includes('schedule = "dual_cosine"'))
  assert.ok(tuned.includes('moss_clean_end = "cycle"'))
  assert.ok(!tuned.includes('moss_lokr_backward'))
  console.log('PASS MOSS checked kernels, cache choices and opt-in schedules in native preflight')
  await button('返回画布', dialog).click()
  await page.keyboard.press('Control+,')
  await button('English').click()
  await page.locator('html[lang="en"]').waitFor()
  await page.keyboard.press('Escape')
  await page.locator('.block.runtime').press('Enter')
  const filter = page.locator('.inspector input[type=search]').first()
  await filter.fill('runtime.moss_flash_varlen')
  const flash = page.locator('[id="in-runtime.moss_flash_varlen"]')
  await flash.waitFor()
  assert.equal(await flash.isChecked(), true)
  assert.match(await page.locator('.inspector').innerText(), /Flash Varlen attention/)
  await filter.fill('runtime.moss_gate_gradient')
  const gate = page.locator('[id="in-runtime.moss_gate_gradient"]')
  await gate.waitFor()
  assert.equal(await gate.isChecked(), true)
  assert.match(await page.locator('.inspector').innerText(), /Gate gradient encoding/)
  console.log('PASS optional CUDA flags in native preflight and English inspector, no CUDA task submitted')
}, opts)
