import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'
import { experimentTemplate } from '../src/flow/templates.ts'
import { layout } from '../src/flow/visual.ts'
import { link } from '../src/flow/graph.ts'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const tiny = (await work(opts.native)).flow,
    w = experimentTemplate()
  const get = (id) => w.nodes.find((n) => n.id === id)
  for (const kind of ['model', 'dataset', 'subset'])
    get(kind).params = tiny.nodes.find((n) => n.kind === kind).params
  get('validation').params['data.validation_every'] = 3
  get('grad_monitor').params['training.gradient_every'] = 2
  const runtime = tiny.nodes.find((n) => n.kind === 'runtime')
  w.nodes.push(runtime)
  for (const lane of ['a', 'b']) {
    const task = 'train-' + lane
    get(task).params['training.max_steps'] = 4
    const output = get('output-' + lane)
    output.params = {
      ...tiny.nodes.find((n) => n.kind === 'output').params,
      ...output.params,
      'training.save_every': 2,
    }
    w.edges.push(link(runtime.id, task, 'runtime'))
  }
  w.nodes = layout(w)
  await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), w)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  const ids = []
  let extraLookups = 0
  page.on('request', (req) => {
    if (req.url().includes('workflow=') && req.url().includes('target=')) extraLookups++
  })
  async function queue(task) {
    await page.locator('.choose-target').selectOption(task)
    await page.locator('.topbar .primary').click()
    await page.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 20000 })
    assert.equal(
      await page.locator('.check-tag.failed').count(),
      0,
      await page.locator('.check').innerText(),
    )
    assert.match(
      await page.locator('.validation-summary').innerText(),
      /训练 2 张.*验证 1 张.*每次验证 1 张/,
    )
    await page.locator('.check button.primary').filter({ hasText: '排队运行' }).click()
    await page.waitForFunction((ids) => {
      const id = document.querySelector('.run-body')?.dataset.current
      return id && !ids.includes(id)
    }, ids)
    const id = await page.locator('.run-body').getAttribute('data-current')
    ids.push(id)
    await page.locator('.panel-toggle').click()
    return id
  }
  await queue('train-a')
  await queue('train-b')
  const signatures = []
  for (const [i, id] of ids.entries()) {
    const row = await waitUntil(async () => {
      const item = await api('/runs/' + id)
      return ['failed', 'succeeded', 'interrupted', 'stopped', 'canceled'].includes(item.status) && item
    })
    assert.equal(row.status, 'succeeded', row.error)
    const snap = await api('/runs/' + id + '/snapshot')
    const config = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
    const result = JSON.parse(await readFile(resolve(row.directory, 'result.json'), 'utf8'))
    assert.equal(config.lora.rank, i ? 16 : 8)
    assert.equal(config.data.validation_split, 0.2)
    assert.equal(config.data.validation_every, 3)
    assert.equal(config.training.gradient_every, 2)
    assert.equal(result.trained_examples, 4)
    assert.equal(row.result.metrics.validation_loss, result.validation_loss)
    for (const group of ['training', 'lora', 'data']) assert.deepEqual(snap.config[group], config[group])
    const { events } = await api('/runs/' + id + '/events?metrics=true')
    const slim = await api(
      '/runs/' + id + '/events?metrics=true&compact=true&limit=1&before=' + (row.seq + 1),
    )
    assert.equal(slim.events[0].gradients, undefined)
    assert.equal(slim.events[0].gradient_layers, 2)
    const previous = await api(
      '/runs/' + id + '/events?metrics=true&compact=true&limit=1&before=' + events[3].seq,
    )
    assert.equal(previous.previous.gradients[0].step, 2)
    assert.equal(
      (await api('/runs/' + id + '/events?limit=1&before=' + (previous.previous.gradients[0].seq + 1)))
        .events[0].gradients.layers.length,
      2,
    )
    assert.deepEqual(
      events.filter((e) => e.validation_id).map((e) => e.step),
      [3, 4],
    )
    assert.deepEqual(
      events.filter((e) => e.gradients).map((e) => e.step),
      [2, 4],
    )
    assert.equal(events[3].gradients.layers.length, 2)
    assert.ok(events[3].gradients.channels.length > 0)
    assert.equal(events[3].validation_examples, 1)
    signatures.push(result.validation_id)
    assert.equal((await api('/runs?workflow=' + w.id + '&target=' + row.target)).total, 1)
    assert.equal((await api('/runs?workflow=another&target=' + row.target)).total, 0)
    console.log('Validated', row.target, id, 'Rank', config.lora.rank, 'validation', result.validation_loss)
  }
  assert.equal(signatures[0], signatures[1])
  assert.equal(extraLookups, 0)
  await page.locator('.panel-toggle').click()
  await click('指标')
  await page.locator('.evaluation').waitFor()
  await page.getByLabel('曲线指标').selectOption('validation_loss')
  await page.locator('.progress-metrics .spark svg[aria-label="验证损失"]').waitFor()
  assert.equal(await page.locator('.progress-metrics .spark circle').count(), 2)
  await page.locator('.gradient-details summary').click()
  await page.locator('.gradient-details table').first().waitFor()
  await page.getByLabel('梯度记录步').selectOption('2')
  await page.locator('.gradient-details table').first().waitFor()
  assert.match(await page.locator('.gradient-details summary').innerText(), /第 2 步/)
  await page.getByLabel('梯度记录步').selectOption('0')
  await page.locator('.gradient-details table').last().scrollIntoViewIfNeeded()
  assert.equal(await page.locator('.gradient-details table').count(), 2)
  await page.screenshot({ path: 'local/experiments-gradient.png' })
  await page.locator('.panel-toggle').click()
  const focus = async (id) => {
    await page.locator('button[title="适应视图 (F)"]').click()
    await page.locator('[data-node=' + id + '] header strong').dblclick()
  }
  await focus('lora-a')
  const changed = page.locator('[id="in-lora.rank"]')
  await changed.fill('6')
  await changed.blur()
  await focus('comparison')
  await click('对比运行记录')
  const box = page.locator('.compare-runs')
  await box.locator('.parameter-comparison').waitFor()
  assert.equal(await box.locator('.differences').count(), 0)
  assert.equal(await box.locator('polyline').count(), 2)
  const ranks = await box
    .locator('.parameter-comparison tr')
    .filter({ hasText: 'lora.rank' })
    .locator('td')
    .allTextContents()
  assert.deepEqual(ranks.slice(1), ['8', '16'])
  await box.getByLabel('对比指标').selectOption('validation_loss')
  assert.equal(await box.locator('circle').count(), 4)
  const plot = box.locator('svg[aria-label="验证损失"]')
  await plot.hover()
  assert.match(await box.locator('.value').innerText(), /A .*步 [34]/)
  assert.doesNotMatch(await box.innerHTML(), /NaN|Infinity/)
  await page.mouse.move(1, 1)
  await page.screenshot({ path: 'local/experiments-compare.png' })
  await box.getByLabel('B 训练分支').selectOption('train-a')
  await box.locator('.differences').filter({ hasText: '同一次运行' }).waitFor()
  await box.getByLabel('B 训练分支').selectOption('train-b')
  await box.locator('.parameter-comparison').waitFor()
  await box.locator('[title="刷新对比数据"]').click()
  await box.locator('.parameter-comparison').waitFor()
  await page.keyboard.press('Escape')
  await box.waitFor({ state: 'hidden' })
  assert.equal((await api('/runs')).total, 2)
  console.log('PASS two real CPU branches, held-out losses, gradient data and immutable rank comparison')
}, opts)
