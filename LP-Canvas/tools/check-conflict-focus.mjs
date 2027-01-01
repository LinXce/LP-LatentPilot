import assert from 'node:assert/strict'
import { link, newBlock } from '../src/flow/graph.ts'
import { fixture, http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

// The engine rejects this combination at validation time, before touching CUDA.
const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const base = (await api('/resources')).roots.find((r) => r.role === 'imports').ref
  const flow = await api('/workflows/import', { native: opts.native, base })
  const find = (kind) => flow.nodes.find((n) => n.kind === kind)
  const key = 'runtime.moss_int8_split'
  find('adapter').params['lora.dora'] = true
  const runtime = find('runtime')
  delete runtime.acceleration
  Object.assign(runtime.params, {
    'runtime.compute_mode': 'fast_int8',
    'runtime.device': 'cuda',
    'training.precision': 'bf16',
    'runtime.base_storage': 'int8',
  })
  const op = newBlock('int8_kernel', runtime.x - 355, runtime.y, { [key]: true }, 'split')
  op.folded = true
  op.card_rows = 1
  flow.nodes.push(op)
  flow.edges.push(link(op.id, runtime.id, 'int8_kernel'))
  flow.view = { x: 340, y: 270, zoom: 0.22 }
  flow.viewport = { w: 680, h: 690 }
  async function load() {
    await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), flow)
    await page.reload()
    await page.locator('.connection i.lit').waitFor()
  }
  await load()
  const click = (name) => page.getByRole('button', { name, exact: true }).first().click()
  const card = page.locator('.block.int8_kernel')
  async function checkLocated(root, field = key) {
    // A row can be present and "visible" to Playwright while clipped by a scroll container.
    const inline = root.startsWith('.block')
    const attr = inline ? 'data-param' : 'data-parameter'
    const selector = root + ' [data-located][' + attr + '="' + field + '"]'
    await page.waitForFunction(
      ({ selector, inline }) => {
        const el = document.querySelector(selector)
        if (!el) return false
        const r = el.getBoundingClientRect()
        const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)
        return el.contains(hit) && (inline || el.contains(document.activeElement))
      },
      { selector, inline },
      { timeout: 2400 },
    )
  }
  async function prepare() {
    await click('训练准备')
    await page.locator('dialog[open] button').filter({ hasText: '高值通道分离需要' }).first().click()
  }
  await click('收起参数')
  await click('预检')
  await page.locator('dialog.check button').filter({ hasText: '定位高值通道分离' }).click()
  await checkLocated('.block.int8_kernel')
  await checkLocated('.inspector')
  const input = page.locator('[id="in-' + key + '"]')
  assert.equal(await input.getAttribute('aria-checked'), 'true')
  await card.getByRole('button', { name: '折叠或展开节点' }).click()
  await card.locator('[data-param="' + key + '"]').waitFor({ state: 'hidden' })
  await page.locator('.inspector input[placeholder="搜索参数 / 原生字段"]').fill('no-match')
  await prepare()
  await checkLocated('.block.int8_kernel')
  await checkLocated('.inspector')
  await page
    .getByRole('button', { name: /训练面板/ })
    .first()
    .click()
  await prepare()
  await checkLocated('.training-panel')
  await click('简洁配置')
  await prepare()
  await checkLocated('.training-panel')
  const focused = page.locator('.training-panel [data-located] :focus')
  assert.equal(await focused.getAttribute('aria-checked'), 'true')
  await focused.click()
  assert.equal(
    await page
      .locator('.training-panel [data-parameter="' + key + '"] [role=switch]')
      .getAttribute('aria-checked'),
    'false',
  )
  // Merged settings use two independent, potentially very long scroll areas.
  flow.nodes = flow.nodes.filter((n) => n.id !== op.id)
  flow.edges = flow.edges.filter((edge) => edge.source !== op.id)
  runtime.params[key] = true
  runtime.card_rows = 2
  await load()
  await click('训练画布')
  await prepare()
  await checkLocated('.block.runtime')
  await checkLocated('.inspector')
  const optional = page.locator('.inspector .optional-parameters')
  await optional.click()
  await page.locator('.block.runtime .details-toggle').click()
  await prepare()
  await checkLocated('.block.runtime')
  await checkLocated('.inspector')
  assert.equal(await optional.getAttribute('aria-expanded'), 'true')
  // Old imports may supply both training duration units. The sidebar link
  // must find the visible input even after the user has filtered it away.
  const task = find('train')
  Object.assign(task.params, { 'training.max_epochs': 5, 'training.max_steps': 40 })
  task.folded = true
  await load()
  await click('训练准备')
  await page.locator('dialog[open] button').filter({ hasText: '轮次和步数' }).first().click()
  await checkLocated('.block.train', 'training.max_epochs')
  await page.locator('.inspector input[placeholder="搜索参数 / 原生字段"]').fill('no-match')
  await page.locator('.inspector .locate-hint').first().click()
  await checkLocated('.inspector', 'training.max_epochs')
  assert.equal((await api('/runs')).total, 0)
  console.log(
    'PASS preflight and preparation reveal the editable conflicting option in the card, inspector and panel, including simple-mode fallback',
  )
}, opts)
