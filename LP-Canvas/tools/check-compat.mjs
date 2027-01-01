import { captureSave } from './save-picker.mjs'
import { withPage } from './with-engine.mjs'
import { fixture, loadNative, http, legacyCatalog } from './flows.mjs'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
const pkg = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8'))
const builtIn = JSON.parse(await readFile(new URL('../src/catalog.json', import.meta.url), 'utf8'))
const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name) => page.getByRole('button', { name, exact: true })
  const requests = () =>
    page.evaluate(() =>
      performance
        .getEntriesByType('resource')
        .filter((r) => r.name.includes('/api/v1/catalog?'))
        .map((r) => r.name),
    )
  assert.deepEqual(await requests(), [])
  const edited = await api('/capabilities')
  const [pair] = Object.keys(edited.catalog_revisions)
  delete edited.catalog_revisions[pair]
  const capPath = '**/api/v1/capabilities'
  await page.route(capPath, (r) => r.fulfill({ json: edited }))
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const tables = await requests()
  assert.equal(tables.length, 1)
  const params = new URL(tables[0]).searchParams
  assert.equal(params.get('base_model') + '/' + params.get('adapter'), pair)
  await page.unroute(capPath)
  console.log('PASS matching catalogs reuse bundled data and only a missing revision fetches its table')
  // Old engines interpret a non-empty prompt list as automatic end sampling.
  // Do not send them a disabled branch with an unrecognised switch.
  const restoreCatalog = await legacyCatalog(page, 'sample.enabled')
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const checks = []
  const observe = (request) => {
    if (request.method() === 'POST' && request.url().endsWith('/checks')) checks.push(request.url())
  }
  page.on('request', observe)
  await page.locator('.topbar .primary').click()
  await page
    .locator('dialog.check')
    .getByText(/当前引擎不支持采样开关/)
    .first()
    .waitFor()
  assert.deepEqual(checks, [])
  page.off('request', observe)
  await restoreCatalog()
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await loadNative(page, opts.native.replace('name = "same"', 'name = "private-name-qa"'))
  await page.locator('.connection').click()
  await button('环境检查').click()
  const env = page.getByRole('region', { name: '本机运行环境' })
  await env.waitFor()
  assert.match(await env.innerText(), /Python .*PyTorch/)
  assert.match(await env.innerText(), /固定依赖匹配\s*\d+\s*\/\s*\d+/)
  await button('收起检查').click()
  assert.equal(await env.count(), 0)
  const readSaved = await captureSave(page)
  await button('导出诊断').click()
  const text = (await readSaved()).content
  const report = JSON.parse(text)
  assert.equal(report.canvas, pkg.version)
  assert.equal(report.environment.engine_version, builtIn.capabilities.engine_version)
  assert.ok(report.environment.dependencies.torch)
  assert.ok(
    !/private-name-qa|[A-Z]:\\\\|qa-run-|imports_|token"|executable|@data_|negative_prompt/.test(text),
  )
  await page.keyboard.press('Escape')
  const caps = await api('/capabilities')
  delete caps.catalog_revisions
  // A desktop may reuse a pre-upgrade service for an active training.
  const single = {
    ...structuredClone(caps),
    features: caps.features.filter(
      (f) =>
        ![
          'library_sets',
          'library_sort',
          'dataset_gallery',
          'dataset_quality',
          'storage',
          'local_tuning',
          'browse_filter',
          'vae_encode_cpu',
          'vram_budget',
        ].includes(f),
    ),
  }
  single.nodes.subset.title = '数据子集'
  single.nodes.subset.outputs[0].label = '子集'
  single.nodes.dataset.title = '数据集'
  single.nodes.dataset.inputs.find((pin) => pin.id === 'subset').label = '数据子集'
  single.nodes.dataset.outputs[0].label = '数据集'
  single.nodes.caption.title = '字幕处理'
  single.nodes.caption.outputs[0].label = '字幕'
  single.nodes.subset.inputs.find((pin) => pin.id === 'caption').label = '字幕'
  const path = '**/api/v1/capabilities'
  await page.route(path, (r) => r.fulfill({ json: single }))
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await page.locator('.block.runtime header strong').click()
  assert.equal(await button('本机测速').count(), 0)
  await button('设置').click()
  await page.getByRole('tab', { name: '存储空间' }).click()
  await page.getByText('请连接支持存储管理的本机引擎。').waitFor()
  assert.equal(await button('预览清理').count(), 0)
  await page.keyboard.press('Escape')
  await page.locator('.settings-page').waitFor({ state: 'hidden' })
  await button('新建工作流').click()
  const picker = page.locator('dialog.new-workflow')
  assert.equal(await picker.locator('.tier-filter').count(), 0)
  assert.doesNotMatch(await picker.locator('.choices').innerText(), /512 试训|4 GB/)
  assert.equal(await picker.getByRole('heading', { name: '显存预设' }).count(), 0)
  await picker.getByRole('button', { name: '取消', exact: true }).click()
  for (const [kind, title] of [
    ['subset', '数据集'],
    ['dataset', '数据集处理'],
    ['caption', '文本标签'],
  ])
    assert.equal(
      await page.locator('.library .entry[data-kind="' + kind + '"] .choice-name').innerText(),
      title,
    )
  assert.equal(
    await page.locator('.block.subset .pin.out[data-pin="subset"]').first().getAttribute('title'),
    '数据集 输出',
  )
  assert.equal(
    await page.locator('.block.dataset .pin.out[data-pin="data"]').first().getAttribute('title'),
    '训练数据 输出',
  )
  const width = () => page.locator('.nav-rail').evaluate((e) => e.getBoundingClientRect().width)
  const wide = await width()
  const toggler = button('折叠侧边栏')
  assert.ok(
    await toggler.evaluate((e) =>
      getComputedStyle(e)
        .transitionDuration.split(',')
        .some((t) => parseFloat(t) > 0),
    ),
  )
  await toggler.click()
  await page.waitForFunction(
    (w) => document.querySelector('.nav-rail').getBoundingClientRect().width < w * 0.5,
    wide,
  )
  await button('模型管理').click()
  await page.getByText(/当前服务仅支持单组/).waitFor()
  await page.getByText('此服务仅按最近更新排列').waitFor()
  assert.equal(await button('按访问时间排序').count(), 0)
  await button('新建模型').click()
  await page.locator('.entry-form .model-bindings').waitFor()
  assert.equal(await button('添加路径组').count(), 0)
  await page.keyboard.press('Escape')
  await page.locator('.entry-form').waitFor({ state: 'detached' })
  assert.equal(await page.locator('.block.subset .dataset-preview-button').count(), 0)
  await button('数据集管理').click()
  await button('新建数据集').click()
  assert.equal(await button('预览图片').count(), 0)
  await page.locator('.entry-form').waitFor()
  assert.equal(
    await page.locator('.entry-form').getByRole('button', { name: '添加数据集', exact: true }).count(),
    0,
  )
  await page.keyboard.press('Escape')
  await page.locator('.entry-form').waitFor({ state: 'detached' })
  await button('训练画布').click()
  await button('展开侧边栏').click()
  await page.waitForFunction(
    (w) => document.querySelector('.nav-rail').getBoundingClientRect().width === w,
    wide,
  )
  await page.unroute(path)
  await page.emulateMedia({ reducedMotion: 'reduce' })
  console.log('PASS normal motion, collapsed navigation and pre-upgrade single resource mode')
  // A previous engine advertises only its original compact nodes and sockets.
  const legacy = structuredClone(caps)
  legacy.features = legacy.features.filter(
    (f) =>
      ![
        'control',
        'output_sink',
        'training_sinks',
        'slider_lora',
        'slider_pairs',
        'training_stages',
        'workflow_links',
        'workflow_versions',
        'batch_training',
        'prompt_sizes',
        'device_monitor',
        'modules',
        'preview',
        'lora_design',
        'layer_groups',
        'batch_planning',
        'low_vram',
        'vae_encode_cpu',
        'vram_budget',
        'experiments',
        'model_projections',
      ].includes(f),
  )
  const policy = legacy.nodes.train.outputs.shift()
  assert.equal(policy.id, 'output')
  legacy.nodes.train.inputs.splice(2, 0, policy)
  legacy.nodes.output.inputs = legacy.nodes.output.inputs.filter((p) => p.id !== 'output')
  legacy.nodes.output.outputs = [policy]
  const sample = legacy.nodes.train.outputs.find((p) => p.id === 'sample')
  legacy.nodes.train.outputs = legacy.nodes.train.outputs.filter(
    (p) => !['sample', 'checkpoint'].includes(p.id),
  )
  legacy.nodes.train.inputs.push(sample)
  legacy.nodes.sample.inputs = legacy.nodes.sample.inputs.filter((p) => p.id !== 'sample')
  legacy.nodes.sample.outputs = [sample]
  delete legacy.nodes.checkpoint
  delete legacy.nodes.slider
  delete legacy.nodes.train_stage
  delete legacy.components.base_models
  legacy.components.compatibility = legacy.components.compatibility.filter((pair) =>
    pair.base_model.startsWith('moss_'),
  )
  for (const [kind, spec] of Object.entries(legacy.nodes)) {
    if (
      spec.module ||
      ['new_lora', 'layer_group', 'statistics', 'plan_preview', 'comparison', 'preview', 'value'].includes(
        kind,
      )
    )
      delete legacy.nodes[kind]
    else spec.inputs = spec.inputs.filter((p) => !p.module && p.id !== 'value')
  }
  await page.route('**/api/v1/capabilities', (r) => r.fulfill({ json: legacy }))
  await page.waitForTimeout(450)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  assert.equal(await page.locator('.library .entry').count(), 14)
  assert.equal(await page.locator('.library .entry[data-kind="slider"]').count(), 0)
  assert.equal(await page.locator('.library .entry[data-kind="train_stage"]').count(), 0)
  await page.locator('.block.train header strong').click()
  assert.equal(await button('添加训练阶段').count(), 0)
  assert.equal(await page.locator('.device-summary').count(), 0)
  assert.equal(await page.locator('.block.train [data-pin=checkpoint]').count(), 0)
  await page.locator('.block.train [data-pin=sample][data-side=out]').waitFor()
  assert.equal(await page.locator('.block button.split').count(), 0)
  const filter = page.locator('.library input')
  for (const text of ['anima', 'krea2']) {
    await filter.fill(text)
    assert.equal(await page.locator('.library .entry').count(), 0, text)
  }
  await filter.fill('MOSS SFT')
  assert.equal(await page.locator('.library .entry[data-kind="model"]').count(), 1)
  await filter.fill('')
  await page.locator('.flowname').click()
  assert.doesNotMatch(await page.locator('.workflow-list').innerText(), /Anima|Krea|低显存|Slider LoRA/i)
  assert.equal(await page.locator('.workflow-picker .tier-filter').count(), 0)
  assert.equal(await page.locator('.file-menu').getByText('数据处理与预览').count(), 0)
  assert.equal(
    await page.locator('.file-menu').getByRole('button', { name: 'MOSS 分件训练', exact: true }).count(),
    0,
  )
  await page.locator('.flowname').click()
  await page.locator('.block.train [data-pin=output][data-side=out]').waitFor()
  await page.locator('.block.output [data-pin=output][data-side=in]').waitFor()
  const checking = page.waitForRequest('**/api/v1/checks')
  await page.locator('.topbar .primary').click()
  const submitted = (await checking).postDataJSON().flow
  assert.deepEqual(
    submitted.edges.find((e) => e.port === 'output'),
    {
      source: 'output',
      out: 'output',
      target: 'train',
      port: 'output',
    },
  )
  await page.locator('.check-tag.ready').waitFor()
  await page.getByText(/服务缺少训练控制能力/).waitFor()
  assert.equal(await page.locator('.check .primary').count(), 0)
  await page.keyboard.press('Escape')
  await page.route('**/api/v1/session', (r) => r.fulfill({ json: { api: 2, token: 'incompatible' } }))
  await page.reload()
  await page.getByText('离线编辑', { exact: true }).waitFor()
  assert.ok(await page.locator('.topbar .primary').isDisabled())
  await page.locator('.connection').click()
  await page
    .getByText(/本地接口版本不兼容/)
    .first()
    .waitFor()
  await page.keyboard.press('Escape')
  const previous = await page.locator('.block').count()
  await page.locator('[data-kind=chart] .choice-add').click()
  assert.equal(await page.locator('.block').count(), previous + 1)
  assert.equal((await api('/runs')).total, 0)
  console.log('PASS diagnostic data boundary, missing control, API v2 fallback and offline edit')
}, opts)
