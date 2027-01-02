import { withPage } from './with-engine.mjs'
import { fixture, http, waitUntil } from './flows.mjs'
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { readFile, readdir } from 'node:fs/promises'

const opts = await fixture()
opts.args.push('--output', resolve(opts.home, 'output'))
const depth = JSON.parse(
  await readFile(resolve(process.env.LP_FIXTURE, 'model/transformer/config.json'), 'utf8'),
).num_layers
assert.ok(depth === 2 || depth === 42)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, scope = page) => scope.getByRole('button', { name, exact: true })
  const start = page.locator('dialog.new-workflow')
  const form = page.locator('dialog.prepare')
  const check = page.locator('dialog.check')
  const input = (name) => form.getByLabel(name, { exact: true })
  const shot = async (name) => page.screenshot({ path: 'local/journey-' + name + '.png' })
  const close = async (modal) => {
    await page.keyboard.press('Escape')
    await modal.waitFor({ state: 'detached' })
  }
  async function select(name) {
    await button('新建工作流').click()
    await start.locator('.more-examples').click()
    await button(name, start).click()
    await button('创建并配置', start).click()
    await form.waitFor()
  }
  const sampler = page.locator('.block.sample [data-param="sample.enabled"] [role="switch"]')
  await sampler.waitFor()
  assert.equal(await sampler.getAttribute('aria-checked'), 'false')
  await sampler.click()
  assert.equal(await sampler.getAttribute('aria-checked'), 'true')
  await sampler.click()
  assert.equal(await sampler.getAttribute('aria-checked'), 'false')
  await page.locator('.topbar .primary').click()
  await check.locator('.check-tag.failed').waitFor()
  assert.equal(await check.locator('.other-issues button').count(), 2)
  await button('打开训练准备', check).click()
  await form.getByText('3 项待核对').waitFor()
  // The first-launch workflow can still add acceleration from preparation.
  const focused = (locator) => locator.evaluate((el) => el === document.activeElement)
  assert.ok(await input('运行设备').isDisabled())
  await button('添加并连接训练加速').click()
  assert.ok(await focused(input('运行设备')))
  await close(form)
  await page.keyboard.press('Control+z')
  await page.locator('.block.runtime').waitFor({ state: 'detached' })

  const before = await page.locator('.page-tab[aria-selected=true]').innerText()
  await button('新建工作流').click()
  const list = start.locator('.template-choices button')
  const names = () => list.evaluateAll((items) => items.map((item) => item.getAttribute('aria-label')))
  const count = await list.count()
  assert.equal(count, 10)
  assert.equal(await start.locator('.tier-filter').count(), 0)
  const original = await names()
  assert.equal(original[0], '空白画布')
  assert.equal(new Set(original).size, count)
  assert.equal(original.filter((name) => name.endsWith(' · Slider LoRA')).length, 3)
  await page.screenshot({ path: 'local/template-start-all.png' })
  assert.deepEqual(await start.locator('.template-heading').allTextContents(), [
    'MOSS-Image',
    'Anima',
    'Krea 2',
  ])
  assert.ok(original.every((name) => !/\d+ GB|低显存/.test(name)))
  await button('Anima Base · 快速试训', start).click()
  assert.equal(await start.locator('.intro h3').innerText(), 'Anima Base · 快速试训')
  assert.equal(await page.locator('.page-tab[aria-selected=true]').innerText(), before)
  const query = start.getByLabel('搜索工作流模板')
  await query.fill('预热 moss')
  assert.deepEqual(await names(), ['MOSS-Image Base · 常规训练'])
  assert.deepEqual(await start.locator('.template-heading').allTextContents(), ['MOSS-Image'])
  const sft = start.getByRole('radio', { name: 'SFT', exact: true })
  await sft.check()
  assert.deepEqual(await names(), ['MOSS-Image SFT · 常规训练'])
  assert.match(await start.locator('.intro h3').innerText(), /SFT · 常规训练/)
  assert.ok(await sft.evaluate((input) => input.offsetWidth >= 10))
  await start.getByRole('radio', { name: 'Base', exact: true }).check()
  await query.clear()
  await query.press('ArrowDown')
  assert.equal(
    await start.locator('.choices [aria-pressed=true]').getAttribute('aria-label'),
    'MOSS-Image Base · 常规训练',
  )
  await query.press('ArrowUp')
  assert.equal(
    await start.locator('.choices [aria-pressed=true]').getAttribute('aria-label'),
    'MOSS-Image Base · 快速试训',
  )
  for (let i = 0; i < count; i++) {
    await list.nth(i).click()
    assert.equal(await start.locator('.intro h3').innerText(), original[i])
    assert.equal(await start.getByRole('group', { name: '模板训练批次' }).count(), 0)
    assert.equal(
      await start.locator('.choices [aria-pressed=true]').getAttribute('aria-label'),
      original[i],
    )
    assert.equal(await page.locator('.page-tab[aria-selected=true]').innerText(), before)
  }
  const pressed = async (name) =>
    assert.equal(await button(name, start).getAttribute('aria-pressed'), 'true', name)
  await button('MOSS-Image Base · 快速试训', start).click()
  await pressed('智能自动')
  await button('速度优先', start).click()
  await button('MOSS-Image Base · 常规训练', start).click()
  await pressed('速度优先')
  assert.match(await start.locator('.intro').innerText(), /50 轮.*4 轮保存/)
  await sft.check()
  await pressed('智能自动')
  await sft.press('ArrowLeft')
  await pressed('速度优先')
  await button('MOSS-Image Base · Slider LoRA', start).click()
  await pressed('配对图片')
  await button('文本方向', start).click()
  await pressed('文本方向')
  await button('Krea 2 RAW · Slider LoRA', start).click()
  await pressed('配对图片')
  await button('MOSS-Image Base · Slider LoRA', start).click()
  await pressed('文本方向')
  assert.equal(await page.locator('.page-tab[aria-selected=true]').innerText(), before)
  await button('空白画布', start).click()
  await button('创建空白画布', start).waitFor()
  await start.getByLabel('搜索工作流模板').fill('Krea')
  assert.ok((await list.count()) > 0 && (await list.count()) < count)
  await button('取消', start).click()
  assert.equal(await page.locator('.page-tab[aria-selected=true]').innerText(), before)
  await button('新建工作流').click()
  await pressed('智能自动')
  await start.locator('.preview-parts summary').click()
  assert.match(await start.locator('.preview-parts p').innerText(), /底模组件.*训练任务/)
  await button('空白画布', start).click()
  await button('创建空白画布', start).click()
  await page.locator('.blank-graph').waitFor()
  await button('从模板开始').click()
  await button('取消', start).click()
  await page.keyboard.press('Control+z')
  await page.locator('.blank-graph').waitFor()
  await page.locator('.page-tab').first().click()
  assert.equal(await page.locator('.page-tab[aria-selected=true]').innerText(), before)
  await select('LoRA 与 LoKr 对照')
  assert.equal(await input('分辨率').isDisabled(), true)
  assert.equal(await input('输出名称').inputValue(), 'moss-lora')
  await input('选择本次目标').selectOption({ label: 'B · LoKr' })
  assert.equal(await input('输出名称').inputValue(), 'moss-lokr')
  await close(form)
  await select('数据处理与预览')
  await button('预览数据', form).waitFor()
  assert.equal(await input('运行设备').count(), 0)
  await close(form)
  console.log('PASS branch-local setup, preview-only workflow and template browsing without replacement')

  const viewport = page.viewportSize()
  await page.setViewportSize({ width: 360, height: 640 })
  await button('新建工作流').click()
  await query.fill('Krea 2 4GB')
  assert.equal(await start.locator('.intro h3').innerText(), 'Krea 2 RAW · 快速试训')
  assert.match(await start.locator('.template-hint').innerText(), /训练加速.*4 GB/)
  await start.getByLabel('新工作流名称').fill('我的第一个训练')
  await page.screenshot({ path: 'local/4gb-vram-narrow.png' })
  assert.ok(
    await start.evaluate((el) =>
      [el, ...el.querySelectorAll('.template-hint,.modal-content,.choices,.intro,footer')].every(
        (b) => b.scrollWidth <= b.clientWidth + 2,
      ),
    ),
  )
  await query.fill('不存在的模板')
  await button('清空筛选', start).click()
  assert.equal(await start.locator('.intro h3').innerText(), 'MOSS-Image Base · 快速试训')
  assert.deepEqual(await names(), original)
  assert.equal(await start.getByLabel('新工作流名称').inputValue(), '我的第一个训练')
  await button('速度优先', start).click()
  assert.equal(
    await start.locator('.starter-settings').evaluate((el) => el.scrollWidth > el.clientWidth + 2),
    false,
  )
  await button('创建并配置', start).click()
  await form.waitFor()
  assert.ok(
    await form.evaluate((el) =>
      [el, ...el.querySelectorAll('.modal-content,.resource-row,footer,.quick')].every(
        (b) => b.clientWidth + 2 >= b.scrollWidth,
      ),
    ),
  )
  await page.setViewportSize(viewport)
  assert.ok(await focused(form.locator('#setup-model')))
  const paths = page.locator('dialog.paths')
  // A delayed response for a dismissed picker cannot overwrite the reopened picker.
  let unblock
  const blocked = new Promise((resolve) => {
    unblock = resolve
  })
  const started = page.waitForRequest('**/api/v1/library/reference')
  await page.route(
    '**/api/v1/library/reference',
    async (route) => {
      const response = await route.fetch()
      await blocked
      await route.fulfill({ response })
    },
    { times: 1 },
  )
  await form.locator('#setup-model').click()
  await paths.getByLabel('已授权的绝对路径').fill(resolve(process.env.LP_FIXTURE, 'model'))
  const finished = page.waitForResponse('**/api/v1/library/reference')
  await button('使用路径', paths).click()
  await started
  await button('取消', paths).click()
  await form.locator('#setup-model').click()
  await paths.getByLabel('已授权的绝对路径').fill('second')
  unblock()
  await (await finished).finished()
  await page.evaluate(
    () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
  )
  assert.equal(await paths.getByLabel('已授权的绝对路径').inputValue(), 'second')
  assert.equal(await form.locator('#setup-model').getAttribute('title'), null)
  await button('取消', paths).click()
  await form.locator('#setup-model').click()
  await paths.getByLabel('已授权的绝对路径').fill('"' + resolve(process.env.LP_FIXTURE, 'model') + '"')
  await button('使用路径', paths).click()
  await paths.waitFor({ state: 'detached' })
  assert.ok(await focused(form.locator('#setup-model')))
  await form.locator('#setup-model').click()
  await paths.locator('.bound-location').click()
  await button('选用当前目录', paths).click()
  await form.locator('#setup-subset').click()
  await paths.locator('.use-root').first().click()
  await form.locator('#setup-output').click()
  assert.equal(await paths.getByLabel('已授权的绝对路径').count(), 0)
  await paths.locator('.path-list button').first().click()
  await button('选用当前目录', paths).click()
  assert.equal(await input('Batch Size').inputValue(), '1')
  assert.equal(await input('梯度累积').inputValue(), '1')
  const draft = await waitUntil(async () => {
    const w = await page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
    return (
      w?.name === '我的第一个训练' && w.nodes.find((n) => n.kind === 'output')?.params['output.parent'] && w
    )
  })
  const block = (kind) => draft.nodes.find((n) => n.kind === kind)
  assert.equal(block('runtime').acceleration, 'speed')
  assert.equal(block('runtime').params['runtime.compute_mode'], 'fast_int8')
  assert.equal(block('train').params['training.batch_size'], 1)
  assert.equal(block('train').params['training.gradient_accumulation_steps'], 1)
  assert.equal(block('optimizer').params['training.warmup_steps'], 1)
  assert.equal(block('sample').params['sample.enabled'], false)
  const prompts = block('prompts').params
  assert.ok(prompts['sample.negative_prompt'].trim())
  assert.ok(prompts['sample.prompts'][0].prompt.trim())
  if (depth === 42) {
    // Check the unmodified starter, with no CUDA submission.
    const { id } = await api('/checks', { flow: draft, target: draft.target })
    const report = await waitUntil(async () => {
      const r = await api('/checks/' + id)
      return r.state !== 'checking' && r
    })
    assert.equal(report.state, 'ready', JSON.stringify(report.error))
    const { training, runtime, lora } = report.effective
    assert.equal(report.effective.sample.enabled, false)
    assert.ok(report.effective.sample.prompts[0].prompt.trim())
    assert.ok(report.effective.sample.negative_prompt.trim())
    assert.deepEqual(
      [training.optimizer, training.max_steps, training.save_every, training.warmup_steps],
      ['muon', 20, 10, 1],
    )
    assert.deepEqual([training.batch_size, training.gradient_accumulation_steps], [1, 1])
    assert.equal(runtime.base_storage, 'int8')
    assert.equal(report.acceleration.strategy, 'speed')
    // Offline CPU test hosts have no card and no budget for automatic planning.
    assert.equal(runtime.auto_checkpoint, !!report.acceleration.machine)
    if (runtime.auto_checkpoint && runtime.adaptive_cache)
      assert.equal(runtime.adaptive_cache_policy, 'speed')
    assert.deepEqual([lora.rank, lora.alpha, lora.blocks[0], lora.blocks.at(-1)], [32, 128, 10, 41])
    console.log('PASS original 42-layer trial, default batch and accumulation', {
      auto: runtime.auto_checkpoint,
      cache: runtime.adaptive_cache_policy,
    })
  }
  // Adapt only the isolated fixture to the reduced CPU job below.
  Object.assign(block('runtime').params, {
    'runtime.compute_mode': 'deterministic',
    'runtime.base_storage': 'native',
    'runtime.offload_blocks': 0,
  })
  if (depth === 2) block('adapter').params['lora.blocks'] = [0, 1]
  Object.assign(block('sample').params, { 'sample.steps': 2, 'sample.skip_layer': 0 })
  Object.assign(prompts['sample.prompts'][0], { width: 64, height: 64 })
  await close(form)
  await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), draft)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  // Only the switch on the card turns on end-of-training sampling.
  assert.equal(await sampler.getAttribute('aria-checked'), 'false')
  await sampler.click()
  assert.equal(await sampler.getAttribute('aria-checked'), 'true')
  await button('训练准备').click()
  await input('输出名称').fill('第一个训练')
  await input('输出名称').press('Enter')
  assert.ok(await focused(input('输出名称')))
  await input('输出名称').fill('放弃此编辑')
  await input('输出名称').press('Escape')
  assert.equal(await input('输出名称').inputValue(), '第一个训练')
  // All new quick-start templates already expose the acceleration strategy.
  assert.ok(await input('运行设备').isEnabled())
  await input('Batch Size').fill('3')
  await input('Batch Size').press('Enter')
  assert.ok(await focused(input('Batch Size')))
  assert.equal(await button('添加并连接训练加速').count(), 0)
  const run = button('开始预检', form)
  const back = button('返回画布', form)
  assert.equal(await run.getAttribute('class'), 'outline')
  assert.equal(await back.getAttribute('class'), 'primary')
  assert.ok((await run.boundingBox()).x < (await back.boundingBox()).x)
  await input('Batch Size').fill('0')
  assert.ok(await run.isDisabled())
  await input('Batch Size').press('Escape')
  assert.ok(await run.isEnabled())
  assert.equal(await input('Batch Size').inputValue(), '3')
  for (const [field, v] of [
    ['分辨率', '64'],
    ['总更新步数', '4'],
    ['Batch Size', '1'],
    ['梯度累积', '2'],
  ])
    await input(field).fill(v)
  // Keep the last number focused when changing selects to catch a lost uncommitted edit.
  await input('运行设备').selectOption('cpu')
  await input('模型计算精度').selectOption('fp32')
  assert.match(await form.locator('[data-setting="data.resolution"]').innerText(), /0\.004 MP/)
  await shot('setup')
  // Simulate two download plans in the browser. The fixture and service stay
  // offline, and no download is ever submitted.
  let preview = 0
  await page.route('**/api/v1/checks/*', async (route) => {
    if (preview >= 3) return route.continue()
    const response = await route.fetch()
    const data = await response.json()
    if (data.state === 'ready') {
      if (preview === 2) data.expires = 1
      else {
        const file = 'test-only-' + preview + '.safetensors'
        data.state = 'download'
        data.models = {
          ...data.models,
          offline: false,
          missing: [file],
          sizes: { [file]: 12 },
          download_bytes: 12,
          remaining_bytes: 12,
        }
      }
      preview++
    }
    await route.fulfill({ response, json: data })
  })
  await run.click()
  for (let i = 0; i < 2; i++) {
    const permit = check.getByRole('checkbox', { name: /允许本次/ })
    const submit = button('排队补齐并训练', check)
    await check.getByText(new RegExp('test-only-' + i)).waitFor({ timeout: 90000 })
    assert.ok(!(await permit.isChecked()))
    assert.ok(await submit.isDisabled())
    await permit.check()
    assert.ok(await submit.isEnabled())
    // A suspended tab may resume after the deadline but before its timer.
    await page.evaluate(() => {
      const original = Date.now.bind(Date)
      window.restoreTime = () => {
        Date.now = original
      }
      Date.now = () => original() + 3600000
    })
    try {
      await submit.click()
    } finally {
      await page.evaluate(() => window.restoreTime())
    }
    await button('重新预检', check).click()
  }
  await button('重新预检', check).waitFor({ timeout: 90000 })
  assert.equal(await button('排队运行', check).count(), 0)
  assert.equal((await api('/runs')).runs.length, 0)
  await button('重新预检', check).click()
  await button('排队运行', check).waitFor({ timeout: 90000 })
  const summary = await check.locator('.submit-summary').innerText()
  for (const token of ['第一个训练', 'CPU', 'FP32', '分辨率 64', '0.004 MP', '梯度累积 2'])
    assert.ok(summary.toUpperCase().includes(token), summary)
  await shot('check')
  let release
  const gate = new Promise((resolve) => {
    release = resolve
  })
  let posts = 0
  await page.route('**/api/v1/runs', async (route) => {
    if (route.request().method() !== 'POST') return route.continue()
    posts++
    const response = await route.fetch()
    await gate
    await route.fulfill({ response })
  })
  await button('排队运行', check).click()
  try {
    await button('正在提交', check).waitFor()
    assert.ok(await button('关闭对话框', check).isDisabled())
    await page.keyboard.press('Escape')
    assert.equal(await check.getAttribute('aria-busy'), 'true')
    assert.ok(await button('返回画布', check).isDisabled())
  } finally {
    release()
  }
  await page.locator('.run-body').waitFor()
  const row = await waitUntil(async () => {
    const rows = (await api('/runs')).runs
    assert.equal(rows.length, 1)
    return ['succeeded', 'failed'].includes(rows[0].status) && rows[0]
  })
  assert.equal(posts, 1)
  assert.equal(row.status, 'succeeded', row.error)
  assert.equal((await api('/runs/' + row.id)).result?.integrity, 'verified')
  const cfg = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  assert.equal(cfg.sample.enabled, true)
  assert.deepEqual(cfg.sample.prompts, prompts['sample.prompts'])
  assert.equal(cfg.sample.negative_prompt, prompts['sample.negative_prompt'])
  assert.deepEqual(
    [cfg.sample.at_start, cfg.sample.every_steps, cfg.sample.every_epochs, cfg.sample.at_end],
    [false, 0, 0, true],
  )
  const images = (await readdir(resolve(row.directory, 'samples'))).filter((name) => name.endsWith('.png'))
  assert.equal(images.length, 1)
  assert.match(images[0], /00000004/)
  assert.deepEqual(
    [cfg.training.optimizer, cfg.training.warmup_steps, cfg.lora.rank, cfg.lora.alpha],
    ['muon', 1, 32, 128],
  )
  assert.deepEqual(
    [
      cfg.data.resolution,
      cfg.data.recursive,
      cfg.training.max_steps,
      cfg.training.batch_size,
      cfg.training.gradient_accumulation_steps,
      cfg.runtime.device,
      cfg.training.precision,
      cfg.output.name,
    ],
    [64, true, 4, 1, 2, 'cpu', 'fp32', '第一个训练'],
  )
  console.log(
    'PASS path binding, guarded edits, expired plan, new CPU workflow, resolved settings and verified run',
    row.id,
  )
}, opts)
