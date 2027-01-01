import assert from 'node:assert/strict'
import { readFile, readdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, loadNative, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'

// Exercise an unpinned optimizer. Changing the model must not turn a default
// into a user override, or lose draft parameters from the other optimizer.
async function checkOptimizerDefaults(page, native) {
  await loadNative(page, native.replace('[training]', '[training]\nlearning_rate = 0.00013'))
  const card = (kind, key) => page.locator('.block.' + kind + ' [data-param="' + key + '"] select').first()
  const field = (key) => page.locator('.inspector [id="in-training.' + key + '"]')
  const optimizer = card('optimizer', 'training.optimizer')
  const model = card('model', 'components.base_model')
  const adapter = card('adapter', 'components.adapter')
  const focus = async () => {
    await page.locator('button[title="适应视图 (F)"]').click()
    await page.locator('.block.optimizer header strong').click()
    await field('optimizer').waitFor()
  }
  const reset = page.locator('.inspector [data-parameter="training.optimizer"] .modified')
  await focus()
  assert.equal(await optimizer.inputValue(), 'muon')
  assert.equal(await reset.count(), 0)
  await field('momentum').fill('0.88')
  await field('momentum').blur()
  for (const method of ['lokr', 'lora']) {
    await adapter.selectOption(method)
    for (const base of ['anima', 'krea2', 'moss_image_sft', 'moss_image_base']) {
      await model.selectOption(base)
      await focus()
      const moss = base.startsWith('moss_image_')
      assert.equal(await optimizer.inputValue(), moss ? 'muon' : 'adamw')
      assert.equal(await field('optimizer').inputValue(), await optimizer.inputValue())
      assert.equal(await reset.count(), 0)
      assert.equal(await field('momentum').isEnabled(), moss)
      assert.equal(await field('beta1').isDisabled(), moss)
      if (moss) assert.equal(await field('momentum').inputValue(), '0.88')
      const hint = await page
        .locator('.inspector [data-parameter="training.optimizer"] .field-head button[aria-expanded]')
        .getAttribute('title')
      assert.match(hint, moss ? /默认值 Muon/ : /默认值 AdamW/)
    }
  }
  await optimizer.selectOption('adamw')
  await model.selectOption('moss_image_sft')
  await focus()
  assert.equal(await field('optimizer').inputValue(), 'adamw')
  await field('beta1').fill('0.81')
  await field('beta1').blur()
  await reset.click()
  assert.equal(await optimizer.inputValue(), 'muon')
  assert.equal(await field('momentum').inputValue(), '0.88')
  await field('optimizer').selectOption('adamw')
  assert.equal(await field('beta1').inputValue(), '0.81')
  await reset.click()
  assert.equal(await field('learning_rate').inputValue(), '0.00013')
  console.log('PASS model defaults in cards, details, reset, parked values and both adapters')
}

const opts = await fixture()
opts.args.push('--output', resolve(opts.home, 'output'))
const depth = JSON.parse(
  await readFile(resolve(process.env.LP_FIXTURE, 'model/transformer/config.json'), 'utf8'),
).num_layers
assert.ok(depth === 2 || depth === 42, 'Use a tiny 2 or 42 layer CPU fixture')
console.log('Muon fixture', opts.home)
await withPage(async (page, server) => {
  const { api } = await http(server)
  await checkOptimizerDefaults(page, opts.native)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const choose = (key) => page.locator('[id="in-' + key + '"]')
  const setup = page.locator('dialog.prepare')
  const title = 'MOSS-Image Base · 常规训练'
  await button('新建工作流').click()
  await page.getByLabel('搜索工作流模板').fill('Muon')
  await button(title, page.locator('dialog.new-workflow')).click()
  await button('创建并配置').click()
  await setup.waitFor()
  assert.equal(await setup.getByLabel('总轮次', { exact: true }).inputValue(), '50')
  const unit = (root, name) => button('按' + name + '设置', root.locator('.duration-mode'))
  await unit(setup, '步数').click()
  const goal = setup.getByLabel('总更新步数', { exact: true })
  await goal.fill('43')
  await goal.press('Tab')
  await unit(setup, '轮次').click()
  assert.equal(await goal.count(), 0)
  assert.equal(await setup.getByLabel('总轮次', { exact: true }).inputValue(), '50')
  const paths = page.locator('dialog.paths')
  for (const id of ['model', 'subset', 'output']) {
    await setup.locator('#setup-' + id).click()
    await paths.locator('.use-root').first().click()
    await paths.waitFor({ state: 'detached' })
  }
  await page.keyboard.press('Escape')
  await setup.waitFor({ state: 'detached' })
  const card = (kind, key) =>
    page.locator('.block.' + kind + ' [data-param="' + key + '"] :is(input,select)').first()
  assert.equal(await card('optimizer', 'training.optimizer').inputValue(), 'muon')
  assert.equal(await card('train', 'training.max_epochs').inputValue(), '50')
  const train = page.locator('.block.train')
  await unit(train, '步数').click()
  assert.equal(await card('train', 'training.max_steps').inputValue(), '43')
  assert.equal(await card('train', 'training.max_epochs').count(), 0)
  await button('展开训练面板').click()
  const panel = page.locator('.training-panel')
  await unit(panel, '轮次').click()
  assert.equal(await panel.locator('[data-parameter="training.max_epochs"] input').inputValue(), '50')
  assert.equal(await panel.locator('[data-parameter="training.max_steps"]').count(), 0)
  await button('返回画布', panel).click()
  assert.equal(await card('train', 'training.max_epochs').inputValue(), '50')
  assert.equal(await card('output', 'training.save_every_epochs').inputValue(), '4')
  const emaCard = page.locator('.block.output [data-param="output.export_ema"] [role=switch]')
  assert.equal(await emaCard.getAttribute('aria-checked'), 'false')
  await emaCard.click()
  await page.locator('.block.output header strong').click()
  assert.equal(await choose('output.export_ema').getAttribute('aria-checked'), 'true')
  await choose('output.export_ema').click()
  assert.equal(await emaCard.getAttribute('aria-checked'), 'false')
  const emaField = page.locator('.inspector [data-parameter="output.export_ema"]')
  await emaCard.click()
  await emaField.locator('[title="恢复默认"]').click()
  assert.equal(await emaCard.getAttribute('aria-checked'), 'false')
  await emaCard.click()
  await button('恢复节点默认值').click()
  const reset = page.locator('dialog[open]')
  assert.match(await reset.innerText(), /同时导出 EMA\s+开启\s+→\s+关闭/)
  await button('恢复默认', reset).click()
  assert.equal(await emaCard.getAttribute('aria-checked'), 'false')
  await page.keyboard.press('Control+z')
  assert.equal(await emaCard.getAttribute('aria-checked'), 'true')
  await emaCard.click()
  assert.equal(await card('output', 'training.save_every_epochs').inputValue(), '4')
  await page.locator('.block.optimizer header strong').click()
  const extra = button('收起更多参数')
  await extra.waitFor()
  assert.equal(await choose('training.warmup_ratio').isVisible(), true)
  assert.equal(await card('optimizer', 'training.warmup_ratio').inputValue(), '0.05')
  const search = page.getByPlaceholder('搜索参数 / 原生字段')
  await search.fill('预热比例')
  assert.equal(await choose('training.warmup_ratio').inputValue(), '0.05')
  await search.fill('')
  assert.equal(await choose('training.warmup_steps').count(), 0)
  assert.equal(await page.locator('.inspector .warmup-mode [aria-pressed=true]').innerText(), '比例')
  await page.waitForTimeout(560)
  const flow = await page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  const params = (kind) => flow.nodes.find((n) => n.kind === kind).params
  assert.equal(params('sample')['sample.enabled'], false)
  assert.ok(params('prompts')['sample.prompts'][0].prompt.trim())
  assert.ok(params('prompts')['sample.negative_prompt'].trim())
  assert.ok(
    params('model')['model.root'] &&
      params('subset')['data.directory'] &&
      params('output')['output.parent'],
  )
  assert.equal(params('runtime')['runtime.compute_mode'], 'fast_int8')
  assert.equal(params('runtime')['runtime.offload_blocks'], 36)
  assert.equal(params('dataset')['data.resolution'], 1024)
  assert.equal(params('adapter')['lora.rank'], 32)
  assert.equal(params('adapter')['lora.alpha'], 128)
  assert.deepEqual(
    params('adapter')['lora.blocks'],
    Array.from({ length: 32 }, (_, i) => 10 + i),
  )
  assert.equal(params('train')['training.max_steps'], undefined)
  // Full-depth fixture can preflight the unmodified recipe. Never submit this CUDA check.
  if (depth === 42) {
    const { id } = await api('/checks', { flow, target: flow.target })
    const report = await waitUntil(async () => {
      const r = await api('/checks/' + id)
      return r.state !== 'checking' && r
    })
    assert.equal(report.state, 'ready', JSON.stringify(report.error))
    assert.equal(report.effective.training.optimizer, 'muon')
    assert.equal(report.effective.runtime.base_storage, 'int8')
    assert.equal(report.effective.training.warmup_ratio, 0.05)
    assert.equal(report.plan.warmup_steps, 7)
    assert.equal(report.plan.total_steps, 150)
    console.log('PASS original 42-layer Muon template preflight, 150 updates and 7 warmup updates')
  }
  // Only synthetic reduced resolution CPU runs can reach the queue.
  Object.assign(params('runtime'), {
    'runtime.device': 'cpu',
    'training.precision': 'fp32',
    'runtime.compute_mode': 'deterministic',
    'runtime.base_storage': 'native',
    'runtime.offload_blocks': 0,
  })
  params('dataset')['data.resolution'] = 64
  if (depth === 2) params('adapter')['lora.blocks'] = [0, 1]
  await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), flow)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await page.locator('.topbar .primary').click()
  const check = page.locator('dialog.check')
  await check.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 30000 })
  assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
  const summary = await check.locator('.submit-summary').innerText()
  assert.match(summary, /CPU/)
  assert.match(summary, /仅普通权重/)
  assert.match(summary, /Muon.*0\.00005.*恒定.*预热 7 步.*5%/)
  await page.screenshot({ path: 'local/muon-check.png' })
  await button('原生 TOML', check).click()
  const toml = await check.locator('pre').innerText()
  for (const entry of [
    'device = "cpu"',
    'optimizer = "muon"',
    'warmup_ratio = 0.05',
    'max_epochs = 50',
    'save_every_epochs = 4',
    'save_every = 0',
    'export_ema = false',
  ])
    assert.ok(toml.includes(entry), entry)
  assert.doesNotMatch(toml, /^max_steps =/m)
  await button('排队运行', check).click()
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 240000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.native.trim(), toml.trim())
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  for (const section of ['lora', 'training', 'runtime', 'sample'])
    assert.deepEqual(actual[section], snapshot.config[section])
  assert.equal(actual.sample.enabled, false)
  assert.deepEqual(actual.sample.prompts, params('prompts')['sample.prompts'])
  assert.equal(actual.sample.negative_prompt, params('prompts')['sample.negative_prompt'])
  const result = JSON.parse(await readFile(resolve(row.directory, 'result.json'), 'utf8'))
  assert.equal(result.preview_seconds, 0)
  assert.equal(result.sample_errors, 0)
  assert.ok(!(await readdir(row.directory)).includes('samples'))
  assert.equal(actual.training.optimizer, 'muon')
  assert.equal(actual.training.warmup_ratio, 0.05)
  assert.equal(actual.training.warmup_steps, 0)
  assert.equal(actual.training.max_epochs, 50)
  assert.equal(actual.training.save_every_epochs, 4)
  assert.equal(actual.training.save_every, 0)
  assert.equal(actual.training.ema_window, 0.1)
  assert.equal(actual.output.export_ema, false)
  assert.equal(snapshot.config.output.export_ema, false)
  assert.equal(row.result.integrity, 'verified')
  assert.equal(row.result.exports.length, 13)
  assert.ok(row.result.exports.every((item) => !item.ema))
  const exported = await readdir(resolve(row.directory, 'exports'))
  assert.equal(exported.filter((name) => name.endsWith('.safetensors')).length, 13)
  assert.ok(!exported.some((name) => name.includes('-ema')))
  assert.deepEqual(actual.lora.blocks, params('adapter')['lora.blocks'])
  const checkpoints = (await readdir(resolve(row.directory, 'checkpoints')))
    .filter((x) => x.startsWith('step_'))
    .sort()
  const expected = Array.from({ length: 12 }, (_, i) => (i + 1) * 12)
    .concat(150)
    .map((n) => 'step_' + String(n).padStart(8, '0'))
  assert.deepEqual(checkpoints, expected)
  console.log(
    'PASS Muon template, CPU preflight, native TOML, queue snapshot, 50 epochs, 12 periodic and 1 final checkpoint',
  )
}, opts)
