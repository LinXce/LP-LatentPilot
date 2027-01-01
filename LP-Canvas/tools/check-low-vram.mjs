// Run the real new-workflow, node and preflight UI without submitting a GPU job.
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
opts.args.push('--output', resolve(opts.home, 'output'))
const depth = JSON.parse(
  await readFile(resolve(process.env.LP_FIXTURE, 'model/transformer/config.json'), 'utf8'),
).num_layers
assert.ok(depth === 2 || depth === 42)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  async function create() {
    await button('创建并配置').click()
    const setup = page.locator('dialog.prepare')
    const paths = page.locator('dialog.paths')
    for (const id of ['model', 'subset', 'output']) {
      await setup.locator('#setup-' + id).click()
      await paths.locator('.use-root').first().click()
      await paths.waitFor({ state: 'detached' })
    }
    await page.keyboard.press('Escape')
    await setup.waitFor({ state: 'detached' })
  }
  const librarySearch = page.locator('.library input')
  for (const term of ['显存档位', '16GB', '１６ ＧＢ', '4 GiB']) {
    await librarySearch.fill(term)
    assert.equal(await page.locator('.library .entry[data-kind="runtime"]').count(), 1, term)
  }
  await librarySearch.fill('')
  // The six-node starter deliberately keeps optional settings off the canvas.
  await button('展开训练面板').click()
  const starter = page.locator('.training-panel')
  await button('添加训练加速', starter).click()
  await starter.getByLabel('搜索训练参数').fill('显存档位')
  const added = starter.locator('.vram-select')
  assert.equal(await added.inputValue(), 'auto')
  await added.selectOption('g16')
  await button('训练画布').click()
  await page.locator('button[title="适应视图 (F)"]').click()
  const starterCard = page.locator('.block.runtime')
  assert.equal(await starterCard.locator('.vram-select').inputValue(), 'g16')
  assert.equal(await starterCard.locator('[data-param="runtime.vram_budget_gib"] input').inputValue(), '13')
  await waitUntil(async () => {
    const w = await page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
    const rt = w?.nodes.find((n) => n.kind === 'runtime')
    return (
      rt?.params['runtime.vram_budget_gib'] === 13 &&
      w.edges.some((e) => e.source === rt.id && e.port === 'runtime' && e.target === w.target)
    )
  })
  console.log('PASS starter workflow attaches a working runtime node from the training panel')
  if (depth === 42) {
    await button('新建工作流').click()
    const dialog = page.locator('dialog.new-workflow')
    await button('MOSS-Image Base · 常规训练', dialog).click()
    await create()
    await page.locator('.block.runtime header strong').click()
    const card = page.locator('.block.runtime [data-param="runtime.vram_budget_gib"] input')
    const field = page.locator('[id="in-runtime.vram_budget_gib"]')
    const side = page.locator('[id="in-runtime.low_vram"]')
    const picker = page.locator('.block.runtime .vram-select')
    const inspector = page.getByRole('combobox', { name: '显存档位', exact: true })
    async function checkTier(budget, reserve, blocks, ema) {
      await page.locator('.topbar .primary').click()
      const result = page.locator('dialog.check')
      await result.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 30000 })
      assert.equal(await result.locator('.check-tag.failed').count(), 0, await result.innerText())
      await button('原生 TOML', result).click()
      const toml = await result.locator('pre').innerText()
      const number = (key) => Number(toml.match(new RegExp('^' + key + ' = ([^\\n]+)', 'm'))?.[1])
      assert.equal(number('vram_budget_gib'), budget)
      assert.equal(number('train_reserve_gib'), reserve)
      assert.equal(number('offload_blocks'), blocks)
      assert.equal(number('activation_cache_mib'), blocks === depth ? 0 : -1)
      assert.match(toml, new RegExp('^ema_device = "' + ema + '"', 'm'))
      assert.match(toml, /^auto_offload = true/m)
      // An automatic strategy must not pin either manual checkpoint choice.
      assert.match(toml, /^auto_checkpoint = true/m)
      assert.doesNotMatch(toml, /^gradient_checkpointing =/m)
      assert.match(toml, /^vae_tiling = true/m)
      assert.match(toml, /^optimizer = "muon"/m)
      assert.equal(number('max_epochs'), 50)
      assert.equal(number('resolution'), 1024)
      assert.equal(number('rank'), 32)
      await page.keyboard.press('Escape')
      await result.waitFor({ state: 'detached' })
      console.log('PASS runtime selection to preflight TOML', budget, 'GiB', blocks, 'blocks, EMA', ema)
    }
    assert.equal(await picker.inputValue(), 'auto')
    await picker.selectOption('g4')
    assert.equal(await inspector.inputValue(), 'g4')
    assert.equal(await card.inputValue(), '2.75')
    await picker.blur()
    await page.keyboard.press('Control+z')
    assert.equal(await picker.inputValue(), 'auto')
    assert.equal(await field.inputValue(), '0')
    await page.keyboard.press('Control+y')
    assert.equal(await picker.inputValue(), 'g4')
    assert.equal(await field.inputValue(), '2.75')
    await checkTier(2.75, 1.625, 42, 'cpu')
    await inspector.selectOption('g16')
    assert.equal(await picker.inputValue(), 'g16')
    assert.equal(await field.inputValue(), '13')
    await page.screenshot({ path: 'local/runtime-tier-canvas.png' })
    await page
      .locator('.inspector .setting-cell')
      .filter({ has: page.locator('.vram-select') })
      .screenshot({ path: 'local/runtime-tier-picker.png' })
    await page.locator('.block.runtime').screenshot({ path: 'local/runtime-tier-card.png' })
    await checkTier(13, 4.5, 0, 'device')
    await button('展开训练面板').click()
    const panel = page.locator('.training-panel')
    await panel.getByLabel('搜索训练参数').fill('显存档位')
    const panelSelect = panel.locator('.vram-select')
    assert.equal(await panelSelect.inputValue(), 'g16')
    for (const term of ['16GB', '16 GB', '１６ ＧＢ', '4 GiB']) {
      await panel.getByLabel('搜索训练参数').fill(term)
      assert.equal(await panelSelect.inputValue(), 'g16', term)
    }
    await panel.getByLabel('搜索训练参数').fill('显存档位')
    await panelSelect.selectOption('g8')
    assert.equal(await panel.locator('[data-parameter="runtime.vram_budget_gib"] input').inputValue(), '6')
    await page.screenshot({ path: 'local/runtime-tier-panel.png' })
    await button('训练画布').click()
    await page.locator('.block.runtime header strong').click()
    assert.equal(await picker.inputValue(), 'g8')
    await checkTier(6, 2.75, 32, 'cpu')
    await picker.selectOption('restore')
    assert.equal(await inspector.inputValue(), 'auto')
    assert.equal(await card.inputValue(), '0')
    await picker.selectOption('g4')
    assert.equal(await card.inputValue(), '2.75')
    assert.equal(await field.inputValue(), '2.75')
    await card.fill('-1')
    await card.press('Enter')
    assert.equal(await card.inputValue(), '2.75')
    await card.fill('2.5')
    await card.press('Enter')
    assert.equal(await field.inputValue(), '2.5')
    assert.equal(await picker.inputValue(), 'custom')
    assert.equal(await inspector.inputValue(), 'custom')
    await inspector.selectOption('g24')
    assert.equal(await card.inputValue(), '21')
    await checkTier(21, 4.5, 0, 'device')
    await picker.selectOption('restore')
    assert.equal(await inspector.inputValue(), 'custom')
    assert.equal(await field.inputValue(), '2.5')
    await side.click()
    assert.equal(await picker.count(), 0)
    assert.equal(await field.count(), 0)
    await side.click()
    assert.equal(await field.inputValue(), '2.5')
    assert.equal(await card.inputValue(), '2.5')
    await page.screenshot({ path: 'local/4gb-vram-settings.png' })
    await page.locator('.topbar .primary').click()
    const check = page.locator('dialog.check')
    await check.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 30000 })
    assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
    assert.match(await check.locator('.submit-summary').innerText(), /预算 2\.5 GiB/)
    await check.locator('.memory-estimate summary').click()
    assert.match(await check.locator('.memory-estimate').innerText(), /按预算规划[\s\S]*预计卸载 42 层/)
    await button('原生 TOML', check).click()
    assert.match(await check.locator('pre').innerText(), /^vram_budget_gib = 2\.5/m)
    await page.keyboard.press('Escape')
    await check.waitFor({ state: 'detached' })
    await card.fill('0.5')
    await card.press('Enter')
    await page.locator('.topbar .primary').click()
    await check.locator('.check-tag.ready').waitFor({ timeout: 30000 })
    const warning = check.locator('.budget-warning')
    assert.equal(await warning.isVisible(), true)
    assert.ok(
      await warning.evaluate((el) => {
        const box = el.getBoundingClientRect()
        return (
          box.top >= 0 &&
          box.bottom < el.closest('dialog').querySelector('footer').getBoundingClientRect().top
        )
      }),
    )
    assert.ok(await button('排队运行', check).isEnabled())
    await page.screenshot({ path: 'local/4gb-oversized.png' })
    await button('调整预算', warning).click()
    await check.waitFor({ state: 'detached' })
    await card.fill('0')
    await card.press('Enter')
    assert.equal(await card.inputValue(), '0')
    assert.equal(await field.inputValue(), '0')
    assert.equal(await picker.inputValue(), 'auto')
    console.log(
      'PASS 4 GB capacity, decimal edit, invalid rollback, inactive draft, visible warning, follow free space and TOML',
    )
  }
  for (const ultra of [false, true]) {
    const tag = ultra ? 'ultra' : 'low'
    await button('新建工作流').click()
    const dialog = page.locator('dialog.new-workflow')
    const search = dialog.getByLabel('搜索工作流模板')
    const title = ultra ? 'MOSS · 512 试训' : 'MOSS-Image Base · 常规训练'
    await search.fill(ultra ? '极限样例' : 'MOSS · 低显存')
    if (!ultra) assert.match(await dialog.locator('.template-hint').innerText(), /极低显存模式/)
    await page.screenshot({ path: 'local/' + tag + '-vram-picker.png' })
    assert.equal(await dialog.locator('.template-choices button').count(), 1)
    assert.equal(await dialog.locator('.template-choices button').getAttribute('aria-label'), title)
    await button(title, dialog).click()
    const intro = await dialog.locator('.intro').innerText()
    if (ultra) {
      assert.match(intro, /512 · Rank 16 \/ Alpha 64/)
      assert.match(intro, /CPU 编码图像.*损失细节/)
    } else {
      assert.match(intro, /分辨率 1024.*仅使用本地模型/)
      assert.match(await dialog.locator('.starter-settings').innerText(), /Rank 32 \/ Alpha 128/)
    }
    await create()
    if (!ultra) {
      // The former 1024 low-memory workflow is the same recipe with CPU EMA and low_vram.
      await page.locator('.block.train header strong').click()
      await page.getByPlaceholder('搜索参数 / 原生字段').fill('training.ema_device')
      await page.locator('[id="in-training.ema_device"]').selectOption('cpu')
    }
    const toggle = page.locator('.block.runtime [data-param="runtime.low_vram"] [role=switch]')
    const side = page.locator('[id="in-runtime.low_vram"]')
    const read = () => page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
    const param = (w, kind) => w.nodes.find((n) => n.kind === kind)
    await page.locator('.block.runtime header strong').click()
    if (!ultra) await side.click()
    assert.equal(await toggle.getAttribute('aria-checked'), 'true')
    assert.equal(await side.getAttribute('aria-checked'), 'true')
    assert.equal(await page.locator('[id="in-runtime.auto_offload"]').count(), 0)
    const cpu = page.locator('[id="in-runtime.vae_encode_cpu"]')
    assert.equal(await cpu.getAttribute('aria-checked'), String(ultra))
    await cpu.click()
    assert.equal(await cpu.getAttribute('aria-checked'), String(!ultra))
    assert.equal(await side.getAttribute('aria-checked'), 'true')
    await cpu.click()
    await page.screenshot({ path: 'local/' + tag + '-vram-settings.png' })
    // Different configurations can now have the same recipe name. Wait for
    // the current workflow to replace the previous debounced local draft.
    const currentId = await waitUntil(async () => {
      const w = await read()
      return (
        w?.name === title &&
        param(w, 'runtime')?.params['runtime.low_vram'] === true &&
        param(w, 'runtime').params['runtime.vae_encode_cpu'] === ultra &&
        w.id
      )
    })
    await toggle.click()
    await waitUntil(async () => {
      const w = await read()
      return w?.id === currentId && param(w, 'runtime').params['runtime.low_vram'] === false
    })
    const regular = param(await read(), 'runtime')
    assert.equal(regular.params['runtime.vae_encode_cpu'], ultra)
    assert.equal(regular.params['runtime.offload_blocks'], 36)
    assert.equal(regular.params['runtime.activation_offload'], ultra ? false : undefined)
    assert.equal(await page.locator('[id="in-runtime.auto_offload"]').getAttribute('aria-checked'), 'true')
    await side.click()
    await waitUntil(async () => param(await read(), 'runtime').params['runtime.low_vram'])
    const flow = await read()
    assert.equal(await toggle.getAttribute('aria-checked'), 'true')
    assert.equal(param(flow, 'runtime').inactive['runtime.offload_blocks'], 36)
    assert.equal(param(flow, 'runtime').params['runtime.offload_blocks'], undefined)
    assert.equal(param(flow, 'train').params['training.ema_device'], 'cpu')
    // Only adapt the tiny two-block fixture. Leave the full-depth recipe untouched.
    if (depth === 2) {
      param(flow, 'adapter').params['lora.blocks'] = [0, 1]
      await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), flow)
      await page.reload()
      await page.locator('.connection i.lit').waitFor()
    }
    const report = async (w) => {
      const { id } = await api('/checks', { flow: w, target: w.target })
      return waitUntil(async () => {
        const r = await api('/checks/' + id)
        return r.state !== 'checking' && r
      })
    }
    const checked = await report(flow)
    assert.equal(checked.state, 'ready', JSON.stringify(checked.error))
    const { runtime: r, training: t, data } = checked.effective
    assert.ok(r.low_vram && r.activation_offload && r.auto_offload && r.vae_tiling)
    assert.equal(r.activation_cache_mib, 0)
    assert.equal(checked.estimates.offloaded_blocks, depth)
    assert.ok(checked.estimates.projection_host_bytes > 0)
    assert.ok(checked.estimates.update_batch_bytes > 0)
    assert.equal(r.base_storage, 'int8')
    assert.equal(t.optimizer, 'muon')
    assert.equal(t.ema_device, 'cpu')
    assert.equal(t.batch_size, 1)
    assert.equal(t.max_epochs, 50)
    assert.equal(data.resolution, ultra ? 512 : 1024)
    assert.equal(r.vae_encode_cpu, ultra)
    assert.equal(checked.effective.lora.rank, ultra ? 16 : 32)
    assert.equal(checked.effective.lora.alpha, ultra ? 64 : 128)
    assert.equal(checked.effective.output.name, ultra ? 'moss-muon-ultra-vram' : 'moss-muon')
    await page.locator('.topbar .primary').click()
    const check = page.locator('dialog.check')
    await check.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 30000 })
    assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
    assert.match(await check.locator('.submit-summary').innerText(), /极低显存模式/)
    assert.equal((await check.locator('.submit-summary').innerText()).includes('CPU 编码图像'), ultra)
    await page.screenshot({ path: 'local/' + tag + '-vram-check.png' })
    await check.locator('.memory-estimate summary').click()
    assert.match(
      await check.locator('.memory-estimate').innerText(),
      new RegExp('全部 ' + depth + ' 层按需换入'),
    )
    assert.match(await check.locator('.memory-estimate').innerText(), /单组梯度最多/)
    await check.locator('.memory-estimate').scrollIntoViewIfNeeded()
    await page.screenshot({ path: 'local/' + tag + '-vram-estimates.png' })
    await button('生效参数', check).click()
    const filter = check.getByLabel('筛选生效参数')
    for (const [key, value] of [
      ['runtime.offload_blocks', String(depth)],
      ['runtime.activation_cache_mib', '0'],
      ['runtime.vae_tiling', 'true'],
      ['runtime.activation_offload', 'true'],
      ['runtime.auto_offload', 'true'],
      ['runtime.train_reserve_gib', '不使用'],
      ['runtime.vram_budget_gib', '不使用'],
      ['runtime.text_reserve_gib', '不使用'],
    ]) {
      await filter.fill(key)
      const row = check.locator('.source-row').filter({ hasText: key })
      assert.equal(await row.locator('span').nth(1).innerText(), value, key)
      assert.equal(await row.locator('button').innerText(), '极低显存模式')
    }
    await button('原生 TOML', check).click()
    const native = await check.locator('pre').innerText()
    assert.match(native, /^low_vram = true/m)
    assert.match(native, new RegExp('^vae_encode_cpu = ' + String(ultra), 'm'))
    assert.match(native, new RegExp('^resolution = ' + (ultra ? 512 : 1024), 'm'))
    assert.doesNotMatch(native, /^offload_blocks = 36/m)
    assert.match(native, /^ema_device = "cpu"/m)
    console.log(
      'PASS',
      title,
      'template, canvas and side toggles, reversible drafts, effective preflight and TOML',
      depth,
    )
    await page.keyboard.press('Escape')
    await check.waitFor({ state: 'detached' })
  }
}, opts)
