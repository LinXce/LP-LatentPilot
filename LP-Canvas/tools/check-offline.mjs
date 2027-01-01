import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
await withPage(async (page) => {
  await page.route('**/api/**', (r) => r.fulfill({ status: 404, body: 'offline' }))
  await page.reload()
  await page.getByText('离线编辑', { exact: true }).waitFor()
  await page.locator('.flowname').click()
  await page.getByText('空白工作流', { exact: true }).click()
  for (const kind of ['model', 'adapter', 'subset', 'dataset', 'output', 'train'])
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
    ['output', 'output'],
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
})
