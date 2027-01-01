import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http } from './flows.mjs'
import { withPage } from './with-engine.mjs'
import { layout } from '../src/flow/visual.ts'
import { example, newBlock, link } from '../src/flow/graph.ts'
import { intervals } from '../src/flow/intervals.ts'

const button = (name, root) => root.getByRole('button', { name, exact: true })

await withPage(async (page) => {
  const w = example()
  const other = newBlock(
    'subset',
    0,
    0,
    { 'data.directory': '@local/second', 'data.repeats': 2 },
    'candidate',
  )
  w.nodes.push(
    other,
    newBlock('validation', 0, 0, { 'data.validation_split': 0.2 }, 'split'),
    newBlock('state', 0, 0, { 'resume.state': '@local/point' }, 'origin'),
  )
  w.edges.push(
    link('candidate', 'dataset', 'subset'),
    link('split', 'dataset', 'validation'),
    link('origin', 'train', 'initial', 'state'),
  )
  w.nodes = layout(w)
  await page.setViewportSize({ width: 1720, height: 1050 })
  await page.evaluate((w) => {
    localStorage.setItem('lp.canvas.theme', 'dark')
    localStorage.setItem('lp.canvas.inspector-width', '310')
    localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w))
  }, w)
  await page.reload()
  const inspect = (id) => page.locator('[data-node="' + id + '"] header strong').click()
  const inspector = page.locator('.inspector')
  const validation = inspector.locator('.validation-mode')
  const choose = page.locator('dialog.choose-holdout')
  const ratio = inspector.locator('[id="in-data.validation_split"]')
  await inspect('subset')
  const format = inspector.locator('[id="in-data.caption_format"]')
  const fixed = inspector.locator('[data-parameter="data.fixed_caption"]')
  assert.equal(await fixed.locator('.mandatory').count(), 0)
  await format.selectOption('fixed')
  assert.equal(await fixed.locator('.mandatory').count(), 1)
  await fixed.locator('button[aria-expanded]').click()
  assert.match(
    await fixed.locator('.parameter-info').innerText(),
    /必填[\s\S]*默认值\s+无[\s\S]*当前值\s+未填写/,
  )
  await format.selectOption('text')
  assert.equal(await fixed.locator('.mandatory').count(), 0)
  console.log('PASS conditional requirement and empty default in the live inspector')
  await inspect('split')
  assert.equal(await ratio.inputValue(), '0.2')
  await button('独立目录', validation).click()
  assert.ok(await button('确认切换', choose).isDisabled())
  await choose.locator('input').nth(1).check()
  await button('取消', choose).click()
  assert.equal(await ratio.inputValue(), '0.2')
  await button('独立目录', validation).click()
  await choose.locator('input').nth(1).check()
  await button('确认切换', choose).click()
  assert.equal(await validation.locator('[aria-pressed=true]').innerText(), '独立目录')
  assert.equal(await ratio.count(), 1)
  assert.equal(await inspector.locator('input[id="in-data.validation_split"]').count(), 0)
  await page.keyboard.press('Control+z')
  assert.equal(await ratio.inputValue(), '0.2')
  await page.keyboard.press('Control+y')
  await inspect('candidate')
  assert.equal(await validation.locator('[aria-pressed=true]').innerText(), '仅用于验证')
  await button('恢复节点默认值', inspector).click()
  await button('恢复默认', page.locator('dialog')).click()
  assert.equal(await validation.locator('[aria-pressed=true]').innerText(), '仅用于验证')
  await button('参与训练', validation).click()
  assert.match(await choose.innerText(), /将重新参与训练/)
  await button('确认切换', choose).click()
  await inspect('split')
  assert.equal(await ratio.inputValue(), '0.2')
  await inspect('origin')
  const modes = inspector.locator('.start-mode')
  await button('权重初始化', modes).click()
  await page.locator('g[data-edge="origin:weights:train:initial"]').waitFor({ state: 'attached' })
  await button('完整续训', page.locator('.block.weights')).click()
  await page.locator('g[data-edge="origin:state:train:initial"]').waitFor({ state: 'attached' })
  assert.equal(await modes.locator('[aria-pressed=true]').innerText(), '完整续训')
  console.log(
    'PASS independent validation directories, cancel, undo/redo, safe reset and connected starting modes',
  )
})

const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const base = (await api('/resources')).roots.find((r) => r.role === 'imports').ref
  const native =
    opts.native
      .replace('gradient_accumulation_steps = 2', 'gradient_accumulation_steps = 1')
      .replace(
        'max_steps = 4',
        'max_steps = 7\nwarmup_steps = 2\nwarmup_start_ratio = 0.1\ncheckpoint_every = -1\ncheckpoint_every_epochs = -1',
      ) +
    '\n[sample]\nprompts = ["blue lake"]\nwidth = 64\nheight = 64\nsteps = 2\nguidance = 1.0\nat_end = false\n'
  const flow = await api('/workflows/import', { base, native })
  flow.nodes = layout(flow)
  await page.setViewportSize({ width: 1720, height: 1050 })
  await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), flow)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const card = (kind) => page.locator('.block.' + kind).first()
  const inspector = page.locator('.inspector')
  const field = (key, root = inspector) => root.locator('[data-parameter="' + key + '"]')
  const input = (key) => field(key).locator('input')
  const inspect = async (kind) => card(kind).locator('header strong').click()
  const fill = async (control, value) => {
    await control.fill(String(value))
    await control.press('Enter')
  }
  const info = async (key, root = inspector) => {
    const row = field(key, root)
    await row.locator('.field-head button[aria-expanded]').click()
    return row.locator('.parameter-info').innerText()
  }
  await inspect('subset')
  assert.match(await info('data.directory'), /必填[\s\S]*默认值\s+无/)
  await inspect('train')
  assert.match(await info('training.max_steps'), /选填[\s\S]*默认值\s+100 步[\s\S]*当前值\s+7 步/)
  await inspect('optimizer')
  const warmup = inspector.locator('.warmup-mode')
  await info('training.warmup_steps')
  await button('按步数设置', warmup).press('ArrowRight')
  assert.equal(await input('training.warmup_ratio').inputValue(), '0')
  assert.equal(await input('training.warmup_steps').count(), 0)
  await fill(input('training.warmup_ratio'), 0.3)
  assert.match(await field('training.warmup_ratio').locator('.parameter-info').innerText(), /0.3（30%）/)
  assert.equal(await input('training.warmup_start_ratio').inputValue(), '0.1')
  await button('按步数设置', card('optimizer').locator('.warmup-mode')).click()
  assert.equal(await input('training.warmup_steps').inputValue(), '2')
  await button('按比例设置', warmup).click()
  assert.equal(await input('training.warmup_ratio').inputValue(), '0.3')
  await inspector.getByPlaceholder('搜索参数 / 原生字段').fill('预热步数')
  assert.equal(await input('training.warmup_ratio').inputValue(), '0.3')
  console.log('PASS parameter facts, warmup units, search and dependent drafts')
  for (const { kind, steps, epochs, title } of intervals) {
    await inspect(kind)
    const mode = inspector.locator('.interval-mode')
    const onCard = card(kind).locator('.interval-mode')
    const selected = async (text) => {
      for (const group of [mode, onCard])
        assert.equal(await group.locator('[aria-pressed=true]').innerText(), text)
    }
    await selected(kind === 'checkpoint' ? '同时' : '步数')
    await button('轮次', onCard).click()
    await selected('轮次')
    assert.equal(await input(steps).count(), 0)
    await fill(input(epochs), 3)
    await button('步数', mode).click()
    await selected('步数')
    await fill(input(steps), 2)
    assert.equal(await input(epochs).count(), 0)
    await button('同时', mode).click()
    await selected('同时')
    const filter = inspector.getByPlaceholder('搜索参数 / 原生字段')
    await filter.fill(title)
    assert.equal(await input(steps).inputValue(), '2')
    assert.equal(await input(epochs).inputValue(), '3')
    await filter.fill(epochs)
    await selected('同时')
    await filter.clear()
    await fill(input(epochs), 1)
    await button('轮次', mode).click()
    await page.keyboard.press('Control+z')
    await selected('同时')
    await button(kind === 'checkpoint' ? '步数' : '轮次', mode).click()
  }
  const name = '间隔切换与草稿恢复'
  await page.keyboard.press('Control+s')
  const save = page.locator('dialog.entry-form')
  await save.getByLabel('名称', { exact: true }).fill(name)
  await button('保存', save).click()
  await save.waitFor({ state: 'detached' })
  await button('关闭页签 ' + name, page).click()
  await page.getByRole('tab', { name, exact: true }).waitFor({ state: 'detached' })
  await page.keyboard.press('Control+o')
  const picker = page.locator('dialog.new-workflow')
  await picker.locator('.shelf-list').getByText(name, { exact: true }).dblclick()
  await picker.waitFor({ state: 'detached' })
  for (const { kind, steps, epochs } of intervals) {
    await inspect(kind)
    const mode = inspector.locator('.interval-mode')
    assert.equal(
      await mode.locator('[aria-pressed=true]').innerText(),
      kind === 'checkpoint' ? '步数' : '轮次',
    )
    await button('同时', mode).click()
    assert.equal(await input(steps).inputValue(), '2')
    assert.equal(await input(epochs).inputValue(), '1')
  }
  await inspect('optimizer')
  await button('按步数设置', warmup).click()
  assert.equal(await input('training.warmup_steps').inputValue(), '2')
  await button('按比例设置', warmup).click()
  assert.equal(await input('training.warmup_ratio').inputValue(), '0.3')
  console.log('PASS Ctrl+S, close, reopen from local workflows and recover inactive intervals and warmup')
  await button('展开训练面板', page).click()
  const panel = page.locator('.training-panel')
  await button('全部参数', panel).click()
  for (const { steps, epochs } of intervals) {
    assert.equal(
      await field(steps, panel).locator('.interval-mode [aria-pressed=true]').innerText(),
      '同时',
    )
    assert.equal(await field(epochs, panel).locator('input').inputValue(), '1')
  }
  assert.match(await info('training.checkpoint_every', panel), /默认值\s+-1（跟随权重）/)
  const control = field('training.checkpoint_every', panel).locator('.interval-control')
  assert.ok(
    await control.evaluate((element) => {
      const input = element.querySelector('input'),
        unit = element.querySelector('.interval-unit')
      for (const width of [228, 250, 265, 280, 300, 325, 410]) {
        element.style.width = width + 'px'
        const a = input.getBoundingClientRect(),
          b = unit.getBoundingClientRect()
        if (
          a.width < 75 ||
          b.top < a.top ||
          b.bottom > a.bottom ||
          element.scrollWidth > element.clientWidth + 1
        )
          return false
      }
      element.style.removeProperty('width')
      return true
    }),
    'interval units must stay next to the number while resizing',
  )
  await button('返回画布', panel).click()
  console.log('PASS interval modes, panel, inline cards and undo across weights, checkpoints and sampling')
  await page.locator('.topbar .primary').click()
  await page.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 90000 })
  assert.equal(await page.locator('.check-tag.failed').count(), 0, await page.locator('.check').innerText())
  await button('原生 TOML', page).click()
  const toml = await page.locator('.check pre').innerText()
  assert.ok(toml.includes('warmup_ratio = 0.3') && !toml.includes('warmup_steps ='), toml)
  assert.ok(toml.includes('device = "cpu"') && toml.includes('max_steps = 7'))
  await button('排队运行', page).click()
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.native.trim(), toml.trim())
  const worker = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  for (const { kind, steps, epochs } of intervals) {
    const cfg = snapshot.flow.nodes.find((n) => n.kind === kind)
    assert.equal(cfg.drafts, undefined)
    assert.equal(cfg.inactive, undefined)
    for (const [key, num] of [
      [steps, 2],
      [epochs, 1],
    ]) {
      const [section, name] = key.split('.')
      assert.equal(cfg.params[key], num)
      assert.equal(worker[section][name], num)
      assert.equal(snapshot.config[section][name], num)
    }
  }
  assert.equal(worker.training.warmup_ratio, 0.3)
  assert.equal(worker.training.warmup_steps, 0)
  const when = (artifacts) => artifacts.map((r) => r.step).sort((a, b) => a - b)
  const saves = when(row.result.exports),
    states = when(row.result.checkpoints),
    images = when(row.result.samples)
  console.log('CPU outputs', JSON.stringify({ saves, states, images }))
  assert.deepEqual(saves, [2, 3, 4, 6, 7])
  assert.deepEqual(states, saves)
  assert.deepEqual(images, [2, 3, 4, 6])
  console.log(
    'PASS combined intervals in native TOML, snapshot, worker and files, single trigger at step 6',
  )
}, opts)
