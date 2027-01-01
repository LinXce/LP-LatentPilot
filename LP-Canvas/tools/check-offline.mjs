import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
await withPage(async (page) => {
  await page.route('**/api/**', (r) => r.fulfill({ status: 404, body: 'offline' }))
  await page.reload()
  await page.getByText('离线编辑', { exact: true }).waitFor()
  await page.locator('.flowname').click()
  await page.getByText('空白工作流', { exact: true }).click()
  for (const kind of ['model', 'adapter', 'subset', 'dataset', 'train', 'output'])
    await page.locator('[data-kind=' + kind + '] .choice-add').click()
  await page.locator('button[title="自动排布"]').click()
  const connect = async (out, port) => {
    await page
      .locator('.block.' + out + ' [data-side="out"][data-pin="' + port + '"]')
      .click({ force: true })
    await page.locator('.block [data-side="in"][data-pin="' + port + '"]').click({ force: true })
  }
  for (const [kind, port] of [
    ['model', 'base'],
    ['adapter', 'adapted'],
    ['dataset', 'data'],
    ['subset', 'subset'],
    ['train', 'output'],
  ])
    await connect(kind, port)
  assert.equal(await page.locator('.wires g').count(), 5)
  await page.waitForTimeout(470)
  const read = async () => page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  const previous = await read()
  assert.equal(previous.edges.length, 5)
  await page.reload()
  await page.getByText('离线编辑', { exact: true }).waitFor()
  assert.equal(await page.locator('.wires g').count(), 5)
  assert.deepEqual((await read()).edges, previous.edges)
  const future = {
    ...previous,
    nodes: [
      ...previous.nodes,
      { id: 'new', kind: 'future', version: 2, x: 120, y: 18, params: { foreign: 12 } },
    ],
  }
  const input = page.locator('input[type=file]').first()
  const load = async (w) =>
    input.setInputFiles({
      name: 'test.lpflow.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(w)),
    })
  await load(future)
  await page.locator('[data-node=new]').waitFor()
  await load({ ...future, format: 99 })
  await page.locator('.toast').filter({ hasText: '不兼容' }).waitFor()
  await page.waitForTimeout(450)
  assert.deepEqual((await read()).nodes.at(-1).params, { foreign: 12 })
  console.log('PASS offline blank to six nodes, edges saved, forward version never overwrites original')

  const priorBytes = await page.evaluate(() => {
    const key = 'lp.canvas.workflow.v1'
    const w = JSON.parse(localStorage.getItem(key))
    w.name = '测试'
    w.note = ''
    const size = () => new TextEncoder().encode(JSON.stringify(w)).length
    w.note = '图'.repeat(Math.floor((2 ** 21 - 50 - size()) / 3))
    localStorage.setItem(key, JSON.stringify(w))
    return size()
  })
  await page.reload()
  await page.getByText('离线编辑', { exact: true }).waitFor()
  await page.locator('.page-tab[aria-selected=true]').dblclick()
  const name = page.locator('.workflow-pages').getByLabel('重命名工作流')
  await name.fill('图'.repeat(48))
  await name.press('Enter')
  await page.locator('.toast').filter({ hasText: '超过 2 MiB' }).waitFor()
  assert.equal(
    await page.evaluate(
      () => new TextEncoder().encode(localStorage.getItem('lp.canvas.workflow.v1')).length,
    ),
    priorBytes,
  )
  await page.keyboard.press('Control+z')
  await page.reload()
  await page.getByRole('tab', { name: '测试', exact: true }).waitFor()
  console.log('PASS oversized UTF-8 drafts cannot replace the last recoverable workflow')

  // Reopen an existing v1 tab whose selected edge pointed into the task.
  const legacy = structuredClone(previous)
  const policy = legacy.nodes.find((n) => n.kind === 'output')
  const task = legacy.nodes.find((n) => n.kind === 'train')
  const oldEdge = legacy.edges.find((e) => e.port === 'output')
  Object.assign(oldEdge, { source: policy.id, target: task.id })
  Object.assign(policy, { x: 310, y: 452, params: { 'output.name': 'old-job', 'training.save_every': 17 } })
  legacy.view = { x: 0, y: 0, zoom: 0.8 }
  legacy.viewport = { w: 754, h: 808 }
  await page.addInitScript(
    ({ flow, selectedEdge }) => {
      const primary = 'lp.canvas.workflow.v1'
      localStorage.setItem(primary, JSON.stringify(flow))
      localStorage.setItem(
        'lp.canvas.pages.v1.' + primary,
        JSON.stringify([
          {
            id: flow.id,
            revision: flow.revision,
            dirty: false,
            selected: [],
            edge: selectedEdge,
          },
        ]),
      )
    },
    { flow: legacy, selectedEdge: [policy.id, 'output', task.id, 'output'].join(':') },
  )
  await page.reload()
  await page.getByText('离线编辑', { exact: true }).waitFor()
  const line = page.locator('.wires g.picked')
  await line.waitFor({ state: 'attached' })
  assert.equal(await line.getAttribute('data-edge'), [task.id, 'output', policy.id, 'output'].join(':'))
  const place = await page.locator('.stage').boundingBox()
  const src = await page.locator('.block.train').boundingBox()
  const dst = await page.locator('.block.output').boundingBox()
  assert.ok(
    src.x + src.width < dst.x &&
      dst.x + dst.width <= place.x + place.width &&
      dst.y + dst.height <= place.y + place.height,
  )
  assert.equal(await page.locator('.page-tab .dirty').count(), 0)
  await page.keyboard.press('Delete')
  assert.equal(await page.locator('.wires g').count(), 4)
  await page.keyboard.press('Control+z')
  assert.equal(await page.locator('.wires g').count(), 5)
  await page.waitForTimeout(490)
  const restored = await read()
  assert.deepEqual(restored.nodes.find((n) => n.id === policy.id).params, policy.params)
  assert.deepEqual(
    restored.edges.find((e) => e.port === 'output'),
    { ...oldEdge, source: task.id, target: policy.id },
  )
  console.log('PASS legacy tab view, selection, save policy, undo and local draft')
})
