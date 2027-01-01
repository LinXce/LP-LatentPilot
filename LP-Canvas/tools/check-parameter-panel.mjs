import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
import { example, newBlock, link } from '../src/flow/graph.ts'
await withPage(async (page) => {
  const w = example()
  const second = { ...newBlock('train', 1300, 400, { 'training.batch_size': 6 }, 'other'), label: '目标 B' }
  w.nodes.push(second, newBlock('output', 1660, 400, { 'output.name': 'other' }, 'out2'))
  w.edges.push(
    link('adapter', 'other', 'adapted'),
    link('dataset', 'other', 'data'),
    link('other', 'out2', 'output'),
  )
  for (let i = 0; i < 26; i++) {
    const sub = newBlock('subset', -320, 400 + i * 275, {}, 'sub' + i)
    sub.label = '样本集 ' + i
    w.nodes.push(sub)
    w.edges.push(link(sub.id, 'dataset', 'subset'))
  }
  await page.waitForFunction(() => localStorage.getItem('lp.canvas.workflow.v1'))
  await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), w)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const form = page.locator('.training-panel')
  const btn = (name, root = page) => root.getByRole('button', { name, exact: true })
  await btn('展开训练面板').click()
  const nav = form.locator('.section-links')
  const search = form.getByLabel('搜索训练参数')
  const scope = form.getByLabel('参数范围')
  assert.equal(await nav.getByText('目标 B', { exact: true }).count(), 0)
  assert.equal(await form.locator('.training-section').count(), 18)
  assert.match(await form.locator('[data-section=model] .shared-note').innerText(), /影响 2 个目标/)
  await btn('样本集 25', nav).click()
  const last = form.locator('[data-section=sub25]')
  assert.ok(await last.isVisible())
  assert.equal(await btn('样本集 25', nav).getAttribute('aria-current'), 'true')
  const view = form.locator('.parameter-scroll')
  const top = await view.evaluate((el) => el.scrollTop)
  assert.ok(top > 0)
  // A covered editor skips layout and paint. Resizing the rail behind the
  // overlay must not clear the current parameter page or scroll offset.
  for (const settings of [true, false]) {
    if (settings) await page.locator('.settings-trigger').click()
    else {
      await page.locator('.panel-toggle').click()
      await page.locator('.resize-monitor').click()
    }
    assert.ok(await view.evaluate((el) => !!el.closest('[inert]')))
    for (let i = 0; i < 2; i++) await page.locator('.rail-toggle').click()
    if (settings) await page.locator('.return-board').click()
    else {
      await page.locator('.resize-monitor').click()
      await page.locator('.panel-toggle').click()
    }
    assert.ok(await last.isVisible())
    assert.equal(await btn('样本集 25', nav).getAttribute('aria-current'), 'true')
    assert.equal(await view.evaluate((el) => el.scrollTop), top)
  }
  console.log('PASS parameter position across tool pages, full monitor and rail resizes')
  await search.fill('training.batch_size')
  await search.dispatchEvent('keydown', { isComposing: true, bubbles: true, key: 'Enter' })
  assert.ok(await search.evaluate((el) => el === document.activeElement))
  await search.press('Enter')
  assert.ok(
    await form
      .locator('[data-parameter="training.batch_size"]')
      .evaluate((el) => el.contains(document.activeElement)),
  )
  await page.keyboard.press('Control+f')
  await search.press('Escape')
  assert.ok(await last.isVisible())
  assert.equal(await btn('样本集 25', nav).getAttribute('aria-current'), 'true')
  assert.equal(await view.evaluate((el) => el.scrollTop), top)
  await search.fill('not-an-option')
  await btn('清空参数搜索', form).click()
  assert.ok(await last.isVisible())
  assert.equal(await view.evaluate((el) => el.scrollTop), top)
  console.log('PASS multi-page search, IME, Enter, Escape, original section and scroll position')
  await search.fill('样本集')
  const seen = []
  let matches = 0
  assert.equal(await nav.locator('button').count(), 26)
  for (;;) {
    const ids = await form
      .locator('.training-section')
      .evaluateAll((nodes) => nodes.map((node) => node.dataset.section))
    const size = await form.locator('[data-parameter]').count()
    assert.ok(ids.length && ids.length <= 18 && size > 0 && size <= 128)
    seen.push(...ids)
    matches += size
    const next = btn('下一页参数')
    if (await next.isDisabled()) break
    assert.ok(seen.length < 26)
    await next.click()
  }
  assert.deepEqual(
    seen,
    Array.from({ length: 26 }, (_, i) => 'sub' + i),
  )
  assert.equal(Number.parseInt(await form.locator('.form-total').innerText(), 10), matches)
  await btn('样本集 0', nav).click()
  assert.ok(await form.locator('[data-section=sub0]').isVisible())
  await btn('样本集 25', nav).click()
  assert.ok(await last.isVisible())
  await search.press('Escape')
  assert.ok(await last.isVisible())
  assert.equal(await view.evaluate((el) => el.scrollTop), top)
  console.log('PASS every broad match exactly once, cross-page navigation and restored normal page')
  await btn('上一页参数').click()
  assert.ok(await form.locator('[data-section=model]').isVisible())
  await search.fill('training.batch_size')
  const batch = form.locator('[data-parameter="training.batch_size"] input')
  assert.equal(await batch.count(), 1)
  await batch.fill('3')
  await batch.press('Tab')
  await scope.selectOption('true')
  assert.equal(await batch.count(), 2)
  assert.equal(await batch.nth(1).inputValue(), '6')
  await page.getByLabel('训练目标', { exact: true }).selectOption('other')
  assert.equal(await scope.inputValue(), 'false')
  assert.equal(await search.inputValue(), '')
  await search.fill('training.batch_size')
  assert.equal(await batch.inputValue(), '6')
  await search.fill('not-an-option')
  await btn('训练准备').click()
  await page.locator('[data-resource=model] .node-link').click()
  assert.equal(await search.inputValue(), '')
  assert.ok(await form.locator('[data-parameter="model.root"] :focus').count())
  await search.fill('training.batch_size')
  await page.getByLabel('训练目标', { exact: true }).selectOption('train')
  await search.fill('training.batch_size')
  assert.equal(await batch.inputValue(), '3')
  await search.fill('lora.alpha')
  await btn('模型管理').click()
  await btn('返回训练面板').click()
  assert.equal(await search.inputValue(), 'lora.alpha')
  await btn('训练画布').click()
  assert.equal(await form.count(), 0)
  assert.ok(await page.locator('.stage').isVisible())
  console.log('PASS branch isolation, shared groups, paging, preparation links and library return')
})
