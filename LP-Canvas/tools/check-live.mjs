// Opt-in. Run an explicitly supplied local config via the UI, including real training.
// The input requires model and data roots, an offline TOML and a fresh output parent.
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { templates } from '../src/flow/templates.ts'
import { filterTemplates, previousPlacement } from '../src/flow/templateSearch.ts'
import { loadNative, http, waitUntil } from './flows.mjs'
import { splitOperatorNodes } from './operator-flow.mjs'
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
  template: requestedTemplate,
  tier: requestedTier,
  cacheBudget,
  lowVram: requestedLowVram,
  kernelMode,
  libraryRoundTrip,
  splitOperators,
} = JSON.parse(await readFile(resolve(file), 'utf8'))
// Resolve historical manifests to their base recipe, then apply the requested
// placement through the same runtime selector as an interactive user.
const matches = requestedTemplate ? filterTemplates(templates, requestedTemplate) : []
if (requestedTemplate)
  assert.equal(matches.length, 1, 'Unknown or ambiguous template: ' + requestedTemplate)
const template = matches[0]?.title
const legacyTier = previousPlacement(templates, requestedTemplate ?? '')
if (legacyTier && requestedTier)
  assert.equal(requestedTier, legacyTier, 'Conflicting manifest and template tiers')
const tier = requestedTier ?? legacyTier
const lowVram = requestedLowVram ?? (tier === 'low' || tier === 'ultra')
const content = await readFile(resolve(native), 'utf8')
const moss = model?.startsWith('moss_image_')
const budget = { g24: 21, g16: 13, g8: 6, g4: 2.75 }[tier]
if (tier) {
  assert.ok(template && adapter === 'lora' && (budget || ['regular', 'low', 'ultra'].includes(tier)))
  assert.equal(lowVram, ['low', 'ultra'].includes(tier))
}
function checkRecipe(config) {
  const { training: t, runtime: r, data, lora } = config
  const ultra = tier === 'ultra'
  assert.equal(config.components.base_model, model)
  assert.equal(r.low_vram, lowVram)
  if (budget) {
    assert.equal(r.vram_budget_gib, budget)
    assert.equal(r.auto_offload, true)
    assert.equal(r.activation_offload, tier === 'g4')
    assert.equal(r.train_reserve_gib, { g4: 1.625, g8: moss ? 2.75 : 3.5, g16: 4.5, g24: 4.5 }[tier])
  }
  assert.equal(r.vae_encode_cpu, ultra)
  assert.equal(data.resolution, ultra ? 512 : 1024)
  assert.equal(lora.rank, (model === 'krea2' ? 16 : 32) / (ultra ? 2 : 1))
  assert.equal(lora.alpha, lora.rank * (moss ? 4 : 1))
  assert.equal(lora.targets, moss ? 'all' : 'attention')
  assert.equal(t.optimizer, moss ? 'muon' : 'adamw')
  assert.equal(r.compute_mode, model === 'anima' ? 'fast_bf16' : 'fast_int8')
  assert.equal(t.batch_size, 1)
  if (moss) {
    assert.deepEqual(
      lora.blocks,
      Array.from({ length: 32 }, (_, i) => 10 + i),
    )
    assert.equal(t.ema_device, lowVram || tier === 'g4' || tier === 'g8' ? 'cpu' : 'device')
    assert.equal(t.warmup_ratio, 0.05)
    assert.equal(data.max_tokens, 4096)
  }
}
assert.ok(model && adapter && steps > 0 && Number.isSafeInteger(steps))
assert.ok(roots.models?.length && roots.data?.length && roots.output?.length)
if (splitOperators)
  assert.ok(
    !libraryRoundTrip && moss && adapter === 'lora' && kernelMode === 'auto',
    'splitOperators uses a separate accelerated MOSS LoRA Muon run',
  )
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
  await page.locator('.file-menu').getByRole('button', { name: template, exact: true }).click()
  await page.locator('.page-tab[aria-selected=true]').getByText(template, { exact: true }).waitFor()
  if (budget) {
    const picker = page.locator('.block.runtime .vram-select')
    await picker.selectOption(tier)
    assert.equal(await picker.inputValue(), tier)
    await picker.blur()
  }
  if (tier === 'low') {
    await page.locator('.block.train header strong').click()
    await page.getByPlaceholder('搜索参数 / 原生字段').fill('training.ema_device')
    await page.locator('[id="in-training.ema_device"]').selectOption('cpu')
    await page.locator('.block.runtime header strong').click()
    await page.locator('[id="in-runtime.low_vram"]').click()
  }
  const download = page.waitForEvent('download')
  await page.locator('.flowname').click()
  await page.locator('.export-workflow').click()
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
  if (tier) {
    // Verify the original schedule before explicitly shortening this isolated run.
    const { id } = await api('/checks', { flow: workflow, target: workflow.target })
    const report = await waitUntil(async () => {
      const result = await api('/checks/' + id)
      return result.state !== 'checking' && result
    }, 180000)
    assert.equal(report.state, 'ready', JSON.stringify(report.error ?? report.reason))
    checkRecipe(report.effective)
    if (budget) {
      assert.equal(report.estimates.budget_device_bytes, budget * 2 ** 30)
      console.log(
        'PREFLIGHT',
        tier,
        report.estimates.offloaded_blocks,
        report.estimates.estimated_device_bytes / 2 ** 20,
      )
    }
    const train = workflow.nodes.find((n) => n.kind === 'train').params
    if (moss) {
      assert.equal(report.effective.training.max_epochs, 50)
      assert.equal(report.effective.training.save_every_epochs, 4)
      delete train['training.max_epochs']
    } else {
      assert.equal(report.effective.training.max_steps, 20)
      assert.equal(report.effective.training.save_every, 10)
    }
    assert.ok(steps <= report.plan.total_steps)
    train['training.max_steps'] = steps
    console.log(
      'PASS original template preflight',
      template,
      report.plan.total_steps,
      'updates, test limit',
      steps,
    )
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
  await page.locator('.page-tab[aria-selected=true]').getByText(workflow.name, { exact: true }).waitFor()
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
    ['subset', '从数据集库选用', '应用目录与标签', ['data.directory']],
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
  await page.locator('.page-tab[aria-selected=true]').getByText(title, { exact: true }).waitFor()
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
    if (splitOperators) {
      await splitOperatorNodes(page)
      await page.locator('.block.kernels header strong').click()
      await page.screenshot({ path: resolve(home, 'expanded-operators.png') })
    }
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
      assert.match(
        lengths,
        model === 'anima' ? (tier ? /T5.*Qwen3 最长/ : /T5.*Qwen3 最长[\s\S]*512/) : /5 个模板后缀/,
      )
      await page.locator('.memory-estimate summary').click()
      assert.match(await page.locator('.memory-estimate').innerText(), lowVram ? /显存优先/ : /训练预留/)
    }
    if (lowVram) {
      const memory = page.locator('.memory-estimate')
      if (!(await memory.evaluate((el) => el.open))) await memory.locator('summary').click()
      assert.match(await memory.innerText(), /显存优先.*[\s\S]*单组梯度最多/)
      await memory.scrollIntoViewIfNeeded()
    }
    if (budget) {
      assert.ok((await page.locator('.submit-summary').innerText()).includes('预算 ' + budget + ' GiB'))
      const memory = page.locator('.memory-estimate')
      if (!(await memory.evaluate((el) => el.open))) await memory.locator('summary').click()
      assert.match(await memory.innerText(), /按预算规划[\s\S]*显存预算[\s\S]*预计卸载/)
      await memory.scrollIntoViewIfNeeded()
    }
    await page.screenshot({ path: resolve(home, 'preflight.png') })
    await click('原生 TOML')
    const submitted = await page.locator('.check pre').innerText()
    assert.ok(submitted.includes('base_model = "' + model + '"'))
    assert.ok(submitted.includes('adapter = "' + adapter + '"'))
    assert.match(submitted, /offline = true/)
    assert.equal(Number(submitted.match(/max_steps = (\d+)/)?.[1]), steps)
    if (budget) {
      assert.ok(submitted.includes('vram_budget_gib = ' + budget))
    }
    if (lowVram) assert.match(submitted, /^low_vram = true/m)
    if (tier === 'ultra') assert.match(submitted, /^vae_encode_cpu = true/m)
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
    if (tier) checkRecipe(actual)
    else if (template) {
      assert.equal(actual[adapter].targets, 'attention')
      assert.equal(actual.data.resolution, 1024)
      assert.equal(actual.training.save_every, 10)
      assert.equal(actual.runtime.auto_offload, true)
      assert.equal(actual.runtime.compute_mode, model === 'anima' ? 'fast_bf16' : 'fast_int8')
    }
    if (cacheBudget !== undefined) assert.equal(actual.runtime.activation_cache_mib, cacheBudget)
    if (lowVram) {
      const r = actual.runtime
      assert.ok(r.low_vram && r.auto_offload && r.activation_offload && r.vae_tiling)
      assert.equal(r.activation_cache_mib, 0)
      assert.equal(actual.training.gradient_checkpointing, true)
    }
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
    if (splitOperators) {
      const selected = [
        'lora_kernel',
        'int8_kernel',
        'ffn_kernel',
        'attention_kernel',
        'muon_kernel',
        'transfer',
      ]
      for (const kind of selected)
        assert.equal(snapshot.flow.nodes.filter((n) => n.kind === kind).length, 1, kind)
      assert.equal(actual.training.optimizer, 'muon')
      assert.equal(actual.runtime.kernel_profile, true)
      const events = (await readFile(resolve(row.directory, 'events.jsonl'), 'utf8'))
        .trim()
        .split('\n')
        .map((s) => JSON.parse(s))
      const report = events.find((e) => e.event === 'kernel_dispatch')?.operators
      assert.ok(report?.attention && report.weight_prefetch)
      const profile = events.find((e) => e.event === 'kernel_profile')
      assert.ok(profile && profile.mean_ms.forward > 0 && profile.mean_ms.backward > 0)
      await click('日志')
      const dispatch = page.locator('.log-line.kernel_dispatch')
      await dispatch.locator('summary').first().click()
      const details = await dispatch.locator('.operator-lines').innerText()
      for (const key of ['int8_gemm', 'lora_backward', 'muon_update']) {
        const item = report[key]
        if (!item) continue
        assert.ok(details.includes(item.used + ' / ' + item.calls + ' 次'), key + ' counts')
        assert.equal(item.used + Object.values(item.fallbacks).reduce((a, b) => a + b, 0), item.calls)
        if (key === 'lora_backward' && item.fallbacks.mismatch) {
          assert.ok(item.mismatch_shapes.length > 0 && item.mismatch_shapes.length <= 3)
          for (const shape of item.mismatch_shapes) {
            assert.ok(details.includes(shape.rows + '×' + shape.columns + ' (Rank ' + shape.rank + ')'))
          }
        }
      }
      await dispatch.scrollIntoViewIfNeeded()
      await page.screenshot({ path: resolve(home, 'kernel-dispatch.png') })
      await click('指标')
      console.log('PASS operator nodes, worker and observed log counts', JSON.stringify(report))
    }
    const result = JSON.parse(await readFile(resolve(row.directory, 'result.json'), 'utf8'))
    assert.equal(result.updated, steps)
    assert.equal(result.sample_errors, 0)
    if (tier) {
      const lines = (await readFile(resolve(row.directory, 'events.jsonl'), 'utf8'))
        .trim()
        .split('\n')
        .map((line) => JSON.parse(line))
      if (budget) {
        const plan = lines.find((e) => e.event === 'memory_plan')
        assert.equal(plan.budget_device_bytes, budget * 2 ** 30)
        assert.ok(plan.planning_device_bytes <= Math.min(plan.free_device_bytes, plan.budget_device_bytes))
        console.log(
          'PLACEMENT',
          tier,
          plan.selected_offload_blocks,
          plan.estimated_after_offload_bytes / 2 ** 20,
          plan.planning_device_bytes / 2 ** 20,
        )
      }
      const stages = lines.filter((e) => e.event === 'stage' && e.status === 'completed')
      for (const [name, where] of [
        ['cache-latents', tier === 'ultra' ? 'cpu' : 'cuda'],
        ['cache-text', 'cuda'],
      ]) {
        const stage = stages.find((e) => e.stage === name)
        assert.ok(stage)
        assert.equal(stage.encoding_device, stage.hits === stage.items ? null : where)
        if (where === 'cpu') assert.equal(stage.peak_allocated_mib, undefined)
      }
      assert.equal(result.saved, true)
      assert.equal(result.exports.length, moss ? 2 : 1)
      console.log(
        'PASS runtime, cache devices, checkpoint and exports',
        tier,
        result.peak_allocated_mib,
        'MiB',
      )
    }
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
    if (lowVram) {
      assert.ok(result.peak_allocated_mib > 0 && result.peak_reserved_mib >= result.peak_allocated_mib)
      assert.ok(text.includes((result.peak_reserved_mib / 1024).toFixed(2) + ' GiB'))
      if (result.peak_process_mib)
        assert.ok(text.includes((result.peak_process_mib / 1024).toFixed(2) + ' GiB'))
      await click('日志')
      await page.locator('.log-line.low_vram summary').waitFor()
      assert.match(await page.locator('.log-line.low_vram summary').innerText(), /显存优先.*优化器内存预计/)
      assert.match(
        await page.locator('.log-line.completed summary').innerText(),
        /显存分配峰值.*显存预留峰值/,
      )
      await page.screenshot({ path: resolve(home, 'low-vram-log.png') })
      await click('指标')
      if (!(await performance.evaluate((el) => el.open))) await performance.locator('summary').click()
    }
    await performance.scrollIntoViewIfNeeded()
    await page.screenshot({ path: resolve(home, 'result.png') })
    console.log('PASS live Canvas/worker', model, adapter, steps, 'steps', home)
  },
  { home, args },
)
