import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { splitOperatorNodes } from './operator-flow.mjs'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const block = (kind) => page.locator('.block.' + kind)
  const pick = async (kind) => block(kind).locator('header strong').click()
  const field = (k) => page.locator('[id="in-' + k + '"]')
  const set = async (key, v) => {
    if (typeof v === 'number') {
      await field(key).fill(String(v))
      await field(key).blur()
    } else await field(key).selectOption(v)
    assert.equal(await field(key).inputValue(), String(v))
  }
  const check = page.locator('dialog.check')
  const inspect = async () => {
    await page.locator('.topbar .primary').click()
    await check.locator('.check-tag.ready, .check-tag.failed').waitFor({ timeout: 30000 })
    assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
    await button('原生 TOML', check).click()
    return check.locator('pre').innerText()
  }

  // CUDA settings stop at preflight. Only run the isolated CPU fixture.
  await loadNative(
    page,
    opts.native
      .replace('[training]', '[training]\noptimizer = "muon"')
      .replace('precision = "fp32"', 'precision = "bf16"')
      .replace('device = "cpu"', 'device = "cuda"\ncompute_mode = "fast_int8"\nbase_storage = "int8"'),
  )
  // The compact runtime, training panel and split operator share one value.
  await pick('runtime')
  await button('展开训练面板').click()
  const form = page.locator('.training-panel')
  await form.getByLabel('搜索训练参数', { exact: true }).fill('nvfp4')
  const compact = form.locator('[data-parameter="runtime.nvfp4_backward"] [role=switch]')
  assert.equal(await compact.isChecked(), false)
  await compact.check()
  await button('返回画布', form).click()
  await splitOperatorNodes(page)
  await pick('muon_kernel')
  await set('training.muon_update', 'fused')
  await field('training.muon_batch').click()
  assert.ok(await field('training.muon_update').isDisabled())
  await field('training.muon_batch').click()
  assert.equal(await field('training.muon_update').inputValue(), 'fused')
  await pick('transfer')
  await set('runtime.weight_prefetch', 'overlap')
  await pick('int8_kernel')
  await set('runtime.int8_gemm', 'fused')
  const nvfp4 = field('runtime.nvfp4_backward')
  assert.equal(await nvfp4.isChecked(), true)
  await nvfp4.uncheck()
  assert.equal(await nvfp4.isChecked(), false)
  await nvfp4.check()
  assert.equal(await nvfp4.isChecked(), true)
  await pick('ffn_kernel')
  await set('runtime.ffn_chunk_rows', 2048)
  await field('runtime.ffn_gate_cache').click()
  await pick('attention_kernel')
  await set('runtime.attention_backend', 'cudnn')
  await pick('lora_kernel')
  await set('runtime.lora_backward', 'legacy')
  await set('runtime.lora_forward', 'legacy')
  assert.ok(await field('runtime.lora_backward').isDisabled())
  await set('runtime.lora_forward', 'auto')
  assert.equal(await field('runtime.lora_backward').inputValue(), 'legacy')
  await pick('kernels')
  await page.screenshot({ path: 'local/ops-28.png' })
  const native = await inspect()
  for (const item of [
    'kernel_profile = true',
    'muon_update = "fused"',
    'int8_gemm = "fused"',
    'nvfp4_backward = true',
    'weight_prefetch = "overlap"',
    'ffn_chunk_rows = 2048',
    'ffn_gate_cache = false',
    'attention_backend = "cudnn"',
    'lora_backward = "legacy"',
  ]) {
    assert.ok(native.includes(item), item + ' missing in ' + native)
  }
  await button('返回画布', check).click()
  console.log('PASS six optional operators, inline drafts and CUDA preflight')

  for (const [kind, key, val] of [
    ['muon_kernel', 'training.muon_update', 'legacy'],
    ['transfer', 'runtime.weight_prefetch', 'off'],
    ['ffn_kernel', 'runtime.ffn_chunk_rows', 0],
    ['attention_kernel', 'runtime.attention_backend', 'auto'],
    ['int8_kernel', 'runtime.int8_gemm', 'legacy'],
  ]) {
    await pick(kind)
    await set(key, val)
  }
  assert.equal(await nvfp4.isChecked(), true)
  await nvfp4.uncheck()
  await pick('precision')
  await set('runtime.compute_mode', 'deterministic')
  await set('runtime.device', 'cpu')
  const extra = button('展开更多参数')
  if (!(await field('training.precision').isVisible()) && (await extra.isVisible())) await extra.click()
  await set('training.precision', 'fp32')
  await set('runtime.base_storage', 'native')
  const cpu = await inspect()
  assert.ok(cpu.includes('device = "cpu"') && cpu.includes('compute_mode = "deterministic"'))
  await button('排队运行', check).click()
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 180000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.native.trim(), cpu.trim())
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  for (const group of ['training', 'runtime']) assert.deepEqual(actual[group], snapshot.config[group])
  for (const [key, val] of Object.entries({
    kernel_profile: true,
    weight_prefetch: 'off',
    int8_gemm: 'legacy',
    nvfp4_backward: false,
    lora_backward: 'legacy',
    ffn_chunk_rows: 0,
    ffn_gate_cache: false,
    attention_backend: 'auto',
  }))
    assert.equal(actual.runtime[key], val, key)
  assert.equal(actual.training.muon_update, 'legacy')
  for (const [kind, key] of [
    ['kernels', 'runtime.kernel_profile'],
    ['int8_kernel', 'runtime.int8_gemm'],
    ['lora_kernel', 'runtime.lora_backward'],
    ['ffn_kernel', 'runtime.ffn_chunk_rows'],
    ['muon_kernel', 'training.muon_update'],
    ['transfer', 'runtime.weight_prefetch'],
  ]) {
    assert.deepEqual(
      snapshot.flow.nodes.filter((n) => key in n.params).map((n) => n.kind),
      [kind],
    )
  }
  await button('日志').click()
  const profile = page.locator('.log-line[data-event="kernel_profile"]')
  await profile.locator('summary').first().click()
  assert.match(await profile.innerText(), /训练阶段计时.*CPU[\s\S]*前向[\s\S]*反向[\s\S]*优化器/)
  await page.screenshot({ path: 'local/ops-profile-28.png' })
  console.log('PASS CPU Muon queue snapshot, resolved config, one owner per field and timing log')
}, opts)
