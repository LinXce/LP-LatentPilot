// Opt-in. Run an explicitly supplied local config via the UI, including real training.
// The input requires model and data roots, an offline TOML and a fresh output parent.
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { loadNative, http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const file = process.argv[2]
if (!file) throw Error('Pass a local JSON manifest with native, roots and expected model/adapter')
const {
  native,
  roots,
  model,
  adapter,
  steps,
  rank,
  projections,
  template,
  cacheBudget,
  kernelMode,
  libraryRoundTrip,
} = JSON.parse(await readFile(resolve(file), 'utf8'))
const content = await readFile(resolve(native), 'utf8')
assert.ok(model && adapter && steps > 0 && Number.isSafeInteger(steps))
assert.ok(roots.models?.length && roots.data?.length && roots.output?.length)
if (libraryRoundTrip)
  assert.ok(['auto', 'legacy', 'experimental'].includes(kernelMode), 'libraryRoundTrip requires kernelMode')
const args = Object.entries(roots).flatMap(([role, values]) => {
  assert.ok(['models', 'cache', 'data', 'output', 'restore'].includes(role))
  return values.flatMap((v) => ['--' + role, resolve(v)])
})
await mkdir('local', { recursive: true })
const home = await mkdtemp(resolve('local', 'live-' + model + '-'))
// Exercise shipped templates without copying any optimizer or model defaults
// from the reference TOML. The service translates only the paths into local refs.
async function loadTemplate(page, api) {
  const source = await api('/workflows/import', { native: content })
  await page.locator('.flowname').click()
  await page.locator('.file-menu').getByText(template, { exact: true }).click()
  await page.locator('.flowname').getByText(template, { exact: true }).waitFor()
  const download = page.waitForEvent('download')
  await page.keyboard.press('Control+s')
  const workflow = JSON.parse(await readFile(await (await download).path(), 'utf8'))
  await page.screenshot({ path: resolve(home, 'template.png') })
  const paths = {
    model: [
      'model.root',
      'model.transformer',
      'model.tokenizer',
      'model.text_encoder',
      'model.vae',
      'model.cache_dir',
    ],
    runtime: ['runtime.cache_dir'],
    subset: ['data.directory'],
    output: ['output.parent'],
  }
  for (const [kind, fields] of Object.entries(paths)) {
    const original = source.nodes.find((n) => n.kind === kind)?.params ?? {}
    const target = workflow.nodes.find((n) => n.kind === kind).params
    for (const key of fields) if (original[key]) target[key] = original[key]
  }
  workflow.name += ' · 本机验证'
  await page
    .locator('input[type=file]')
    .first()
    .setInputFiles({
      name: 'template.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(workflow)),
    })
  await page.locator('.flowname').getByText(workflow.name, { exact: true }).waitFor()
}

// Optional exercise for manifests with a compact runtime and a bound subset.
async function useLibrary(page) {
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  const pick = (kind) =>
    page
      .locator('.block.' + kind + ' header strong')
      .first()
      .click()
  for (const [kind, action, apply, fields] of [
    [
      'model',
      '从模型库选用',
      '填入模型路径',
      ['model.root', 'model.transformer', 'model.text_encoder', 'model.tokenizer', 'model.vae'],
    ],
    ['subset', '从数据集库选用', '应用数据集设置', ['data.directory']],
  ]) {
    await pick(kind)
    await click(action)
    await click('从节点保存')
    const form = page.locator('.entry-form')
    await form.getByLabel('名称', { exact: true }).fill('验证 ' + kind)
    await form.getByRole('button', { name: '保存', exact: true }).click()
    const heading = page.getByRole('heading', { name: '验证 ' + kind, exact: true })
    await heading.waitFor()
    await page.keyboard.press('Escape')
    const paths = {}
    for (const key of fields) {
      const item = page.locator('[id="field-' + key + '"] .chosen-path')
      if (!(await item.count())) continue
      paths[key] = await item.locator('button').first().getAttribute('title')
      await item.getByTitle('解除本字段绑定').click()
      assert.equal(await item.count(), 0)
    }
    assert.ok(Object.keys(paths).length)
    await click(action)
    await heading.waitFor()
    await click(apply)
    await page.locator('.resource-window').waitFor({ state: 'hidden' })
    for (const [key, path] of Object.entries(paths)) {
      assert.equal(
        await page
          .locator('[id="field-' + key + '"] .chosen-path button')
          .first()
          .getAttribute('title'),
        path,
      )
    }
  }
  await pick('runtime')
  await click('拆出融合算子')
  await page.locator('.block.kernels').waitFor()
  await page.locator('[id="in-runtime.kernel_mode"]').selectOption(kernelMode)
  await page.screenshot({ path: resolve(home, 'kernel-node.png') })

  // Restore the named workflow from the service before submitting, including
  // the new operator input. The local automatic draft is a blank graph here.
  const title = '本机联调 ' + model
  const shelf = page.locator('.resource-window')
  const heading = shelf.getByRole('heading', { name: title, exact: true })
  await click('资源库')
  await shelf.getByRole('tab', { name: '工作流' }).click()
  await click('保存当前工作流')
  const form = page.locator('.entry-form')
  await form.getByLabel('名称', { exact: true }).fill(title)
  await form.getByRole('button', { name: '保存', exact: true }).click()
  await heading.waitFor()
  await page.keyboard.press('Escape')
  await shelf.waitFor({ state: 'hidden' })
  await page.locator('.flowname').click()
  await click('空白工作流')
  await page.locator('.block.kernels').waitFor({ state: 'detached' })
  await page.locator('.flowname').click()
  await page.locator('.file-menu').getByRole('button', { name: '工作流管理', exact: true }).click()
  await heading.waitFor()
  await shelf.getByRole('button', { name: '打开工作流', exact: true }).click()
  await page.locator('.flowname').getByText(title, { exact: true }).waitFor()
  await pick('kernels')
  assert.equal(await page.locator('[id="in-runtime.kernel_mode"]').inputValue(), kernelMode)
  console.log('PASS model paths, data subset and kernel strategy restored from named workflow', model)
}

await withPage(
  async (page, server) => {
    const { api } = await http(server)
    page.setDefaultTimeout(60000)
    if (template) await loadTemplate(page, api)
    else await loadNative(page, content, false)
    if (libraryRoundTrip) await useLibrary(page)
    await page.locator('.topbar .primary').click()
    await page.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 180000 })
    assert.equal(
      await page.locator('.check-tag.failed').count(),
      0,
      await page.locator('.check').innerText(),
    )
    const click = (name) => page.getByRole('button', { name, exact: true }).click()
    if (model === 'anima' || model === 'krea2') {
      await page.locator('.token-stats summary').click()
      const lengths = await page.locator('.token-stats').innerText()
      assert.match(lengths, model === 'anima' ? /T5.*Qwen3 最长[\s\S]*512/ : /5 个模板后缀/)
      await page.locator('.memory-estimate summary').click()
      assert.match(await page.locator('.memory-estimate').innerText(), /训练预留/)
    }
    await page.screenshot({ path: resolve(home, 'preflight.png') })
    await click('原生 TOML')
    const submitted = await page.locator('.check pre').innerText()
    assert.ok(submitted.includes('base_model = "' + model + '"'))
    assert.ok(submitted.includes('adapter = "' + adapter + '"'))
    assert.match(submitted, /offline = true/)
    assert.equal(Number(submitted.match(/max_steps = (\d+)/)?.[1]), steps)
    await click('排队运行')
    const status = page.locator('.run-body')
    await status.waitFor()
    const id = await status.getAttribute('data-current')
    let row, last
    for (;;) {
      row = await api('/runs/' + id)
      if (row.status !== last) console.log(model, id, row.status)
      last = row.status
      if (!['queued', 'preparing', 'starting', 'running', 'stopping', 'verifying'].includes(last)) break
      await page.waitForTimeout(600)
    }
    assert.equal(row.status, 'succeeded', row.error)
    const snapshot = await api('/runs/' + id + '/snapshot')
    assert.equal(snapshot.native.trim(), submitted.trim())
    if (libraryRoundTrip)
      assert.deepEqual(
        snapshot.flow.nodes.filter((n) => 'runtime.kernel_mode' in n.params).map((n) => n.kind),
        ['kernels'],
      )
    const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
    for (const k of ['components', adapter, 'training', 'runtime', 'sample', 'model', 'data'])
      assert.deepEqual(actual[k], snapshot.config[k], k)
    assert.deepEqual(actual.components, { base_model: model, adapter })
    assert.equal(actual.training.max_steps, steps)
    if (rank !== undefined) assert.equal(actual[adapter].rank, rank)
    if (projections) assert.deepEqual(actual[adapter].projections, projections)
    if (template) {
      assert.equal(actual[adapter].targets, 'attention')
      assert.equal(actual.data.resolution, 1024)
      assert.equal(actual.training.save_every, 10)
      assert.equal(actual.runtime.auto_offload, true)
      assert.equal(actual.runtime.compute_mode, model === 'anima' ? 'fast_bf16' : 'fast_int8')
    }
    if (cacheBudget !== undefined) assert.equal(actual.runtime.activation_cache_mib, cacheBudget)
    if (kernelMode !== undefined) {
      assert.equal(actual.runtime.kernel_mode, kernelMode)
      const start = JSON.parse(await readFile(resolve(row.directory, 'training.started'), 'utf8'))
      const activePolicy = actual.runtime.compute_mode === 'deterministic' ? undefined : kernelMode
      assert.equal(start.kernel_mode, activePolicy)
      const events = (await readFile(resolve(row.directory, 'events.jsonl'), 'utf8')).trim().split('\n')
      const parsed = events.map((line) => JSON.parse(line))
      const training = parsed.find((event) => event.event === 'training')
      assert.equal(training.kernel_mode, activePolicy)
      if (!activePolicy) {
        const fast = ['norm_rope', 'int8_kernels', 'lora_up', 'lora_up_summary']
        assert.equal(
          parsed.some((event) => fast.includes(event.event)),
          false,
        )
      }
      if (parsed.some((event) => event.event === 'lora_up')) {
        const summary = parsed.find((event) => event.event === 'lora_up_summary')
        assert.ok(summary.decisions > 0 && summary.fused_calls + summary.fallback_calls > 0)
        await click('日志')
        const item = page.locator('.log-line.lora_up_summary summary')
        await item.waitFor()
        const counts = await item.innerText()
        assert.ok(counts.includes('融合 ' + summary.fused_calls + ' 次'))
        assert.ok(counts.includes('addmm ' + summary.fallback_calls + ' 次'))
        await page.screenshot({ path: resolve(home, 'operators.png') })
        await click('指标')
      }
    }
    const result = JSON.parse(await readFile(resolve(row.directory, 'result.json'), 'utf8'))
    assert.equal(result.updated, steps)
    assert.equal(result.sample_errors, 0)
    const performance = page.locator('.performance')
    await performance.locator('summary').click()
    const text = await performance.innerText()
    assert.ok(text.includes((result.updated / result.update_seconds).toFixed(2) + ' it/s'))
    if (result.offloaded) assert.ok(text.includes('卸载 ' + result.offloaded + ' 层'))
    for (const key of [
      'setup_seconds',
      'update_seconds',
      'validation_seconds',
      'preview_seconds',
      'save_seconds',
    ]) {
      if (result[key] > 0.01) assert.ok(text.includes(result[key].toFixed(2) + ' 秒'), key + ' ' + text)
    }
    await performance.scrollIntoViewIfNeeded()
    await page.screenshot({ path: resolve(home, 'result.png') })
    console.log('PASS live Canvas/worker', model, adapter, steps, 'steps', home)
  },
  { home, args },
)
