import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { fixture, http, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  await api('/queue', { paused: true })
  const roots = (await api('/resources')).roots
  const source = await api('/library/save', {
    name: '小型浮点底模',
    kind: 'model',
    payload: {
      'components.base_model': 'moss_image_base',
      'model.root': roots.find((r) => r.role === 'models').ref,
    },
  })
  const mode = process.env.LP_FIX_MODE ?? 'fp8'
  const { request, proof } = await api('/models/preview-quantize', {
    id: source.id,
    revision: source.revision,
    mode,
  })
  if (mode === 'w6a8') {
    // A 256-column fixture also exercises an actual UI submission and its proof.
    const button = (name) => page.getByRole('button', { name, exact: true })
    await button('模型管理').click()
    await button('量化副本').click()
    await page.getByRole('radio', { name: 'W6A8 ConvRot' }).check()
    const pack = page.locator('.model-pack')
    await pack.locator('.pack-format').getByText('W6A8 ConvRot').waitFor()
    if (process.env.LP_SHOT)
      await page.screenshot({ path: resolve(process.env.LP_SHOT, 'pack-w6-ready.png') })
    const sent = page.waitForRequest((r) => r.method() === 'POST' && r.url().endsWith('/models/quantize'))
    await button('开始量化').click()
    assert.deepEqual((await sent).postDataJSON(), { ...request, proof })
  } else {
    await api('/models/quantize', { ...request, proof })
  }
  const converted = await waitUntil(async () => {
    const result = await api('/models/quantize')
    assert.notEqual(result.status, 'failed', JSON.stringify(result))
    return result.status === 'complete' && result
  }, 45000)
  const copy = (await api('/library/' + converted.item.id)).payload
  const flow = await api('/workflows/import', {
    base: roots.find((r) => r.role === 'imports').ref,
    native: opts.native,
  })
  const pick = (w, kind) => w.nodes.find((n) => n.kind === kind)
  Object.assign(pick(flow, 'model').params, copy)
  Object.assign(pick(flow, 'runtime').params, {
    'runtime.device': 'cuda',
    'training.precision': 'bf16',
    'runtime.compute_mode': 'fast_int8',
    'runtime.base_storage': 'int8',
    'runtime.int8_gemm': 'fused',
  })
  const submitted = [],
    checked = []
  page.on('request', (r) => {
    if (r.method() !== 'POST') return
    if (r.url().endsWith('/runs')) submitted.push(r.postDataJSON())
    if (r.url().endsWith('/checks')) checked.push(r.postDataJSON().flow)
  })
  await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), flow)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const dialog = page.locator('dialog.check')
  const fix = dialog.locator('.projection-fix')
  const expected = { nvfp4: /NVFP4/, fp8: /FP8/, w6a8: /W6A8 ConvRot/ }[mode]
  await button('训练准备').first().click()
  await button('自动选参').click()
  const adjustment = page.getByRole('checkbox', { name: '调整底模计算方式' })
  await adjustment.waitFor()
  assert.equal(await adjustment.isChecked(), false)
  assert.match(await page.locator('.training-choices').innerText(), expected)
  await page.keyboard.press('Escape')
  await button('预检并运行').click()
  await fix.waitFor({ timeout: 9000 }).catch(async (err) => {
    throw Error((await dialog.innerText()) + ' ' + err)
  })
  assert.match(await dialog.innerText(), expected)
  assert.equal(await dialog.locator('.recovery-tip').count(), 0)
  assert.match(await fix.innerText(), /BF16/)
  assert.equal(await fix.locator('.diff').count(), 3)
  for (const width of [365, 1280]) {
    await page.setViewportSize({ width, height: 800 })
    assert.ok(await fix.evaluate((el) => el.scrollWidth <= el.clientWidth + 1))
    if (process.env.LP_SHOT)
      await dialog.screenshot({ path: resolve(process.env.LP_SHOT, 'projection-fix-' + width + '.png') })
  }
  await button('应用并重新预检', fix).click()
  await button('排队运行', dialog)
    .waitFor({ timeout: 12000 })
    .catch(async (err) => {
      throw Error((await dialog.innerText()) + ' ' + err)
    })
  assert.equal(submitted.length, 0)
  assert.equal(checked.length, 2)
  assert.match(await dialog.innerText(), expected)
  const current = pick(checked[1], 'runtime')
  assert.equal(current.params['runtime.compute_mode'], 'fast_bf16')
  assert.equal(current.params['runtime.base_storage'], 'native')
  assert.equal(current.params['runtime.int8_gemm'], undefined)
  for (const node of checked[1].nodes)
    if (node.kind !== 'runtime') assert.deepEqual(node, pick(checked[0], node.kind))
  await button('排队运行', dialog).click()
  await page.locator('[data-status=queued]').waitFor()
  const id = await page.locator('.run-body').getAttribute('data-current')
  const saved = await api('/runs/' + id + '/snapshot')
  assert.equal(submitted.length, 1)
  assert.deepEqual(saved.flow, checked[1])
  assert.equal(saved.config.runtime.compute_mode, 'fast_bf16')
  assert.equal(saved.config.runtime.base_storage, 'native')
  assert.equal((await api('/runs/' + id)).status, 'queued')
  await page.keyboard.press('Control+z')
  await button('预检').click()
  await fix.waitFor()
  assert.deepEqual(pick(checked.at(-1), 'runtime').params, pick(checked[0], 'runtime').params)
  assert.equal(submitted.length, 1)
  if (mode === 'nvfp4' || mode === 'w6a8') {
    // Optional run with an aligned synthetic DiT and a paused queue.
    const grouped = mode === 'w6a8'
    await button('应用并重新预检', fix).click()
    await button('排队运行', dialog).waitFor()
    const storage = dialog.locator('.projection-storage')
    assert.match(await storage.innerText(), grouped ? /W6A8/ : /四位权重按投影解码，使用 BF16 加速/)
    await page.keyboard.press('Escape')
    const block = (kind) => page.locator('.block.' + kind)
    await block('runtime').press('Enter')
    await button('展开训练面板').click()
    const form = page.locator('.training-panel')
    const key = grouped ? 'runtime.grouped_gemm' : 'runtime.nvfp4_forward'
    await form.getByLabel('搜索训练参数', { exact: true }).fill(key)
    const compact = form.locator('[data-parameter="' + key + '"]').first()
    if (grouped) {
      assert.equal(await compact.locator('select').inputValue(), 'off')
      await compact.locator('select').selectOption('forward')
    } else {
      assert.equal(await compact.locator('[role=switch]').isChecked(), false)
      await compact.locator('[role=switch]').check()
    }
    await button('返回画布', form).click()
    await block('runtime').press('Enter')
    await button('拆出融合算子').click()
    await block('kernels').waitFor()
    await button('全部拆分').click()
    await block('int8_kernel').press('Enter')
    await page.getByPlaceholder('搜索参数 / 原生字段').fill(key)
    const field = page.locator('[id="in-' + key + '"]')
    if (grouped) {
      assert.equal(await field.inputValue(), 'forward')
      await field.selectOption('full')
    } else assert.equal(await field.isChecked(), true)
    await button('预检').click()
    await dialog.locator('.check-tag.ready,.check-tag.failed').waitFor()
    if (await dialog.locator('.check-tag.failed').count()) {
      assert.match(await dialog.innerText(), grouped ? /SM 8/ : /SM 12/)
    } else {
      assert.match(
        await storage.innerText(),
        grouped ? /分组权重计划使用 INT8 前向与输入梯度/ : /计划使用 NVFP4 补偿前向，输入梯度沿用 BF16/,
      )
      await button('原生 TOML', dialog).click()
      assert.match(
        await dialog.locator('pre').innerText(),
        grouped ? /grouped_gemm = "full"/ : /nvfp4_forward = true/,
      )
      await button('排队运行', dialog).click()
      const next = await waitUntil(async () => {
        const current = await page.locator('.run-body').getAttribute('data-current')
        return current && current !== id && current
      }, 10000)
      const saved = await api('/runs/' + next + '/snapshot')
      assert.equal(saved.config.runtime.nvfp4_forward, !grouped)
      assert.equal(saved.config.runtime.grouped_gemm, grouped ? 'full' : 'off')
      assert.equal(saved.config.runtime.nvfp4_backward, false)
      assert.deepEqual(
        saved.flow.nodes.filter((n) => key in n.params).map((n) => n.kind),
        ['int8_kernel'],
      )
      assert.equal((await api('/runs/' + next)).status, 'queued')
    }
  }
  console.log(
    'PASS ' +
      mode +
      ' library copy, explicit projection adjustment, no automatic submission, queued snapshot, undo',
  )
}, opts)
