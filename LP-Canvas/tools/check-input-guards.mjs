import assert from 'node:assert/strict'
import { fixture, http, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'

// Reject bad edits before either the check or the queue receives the old value.
const opts = await fixture()
await withPage(async (page, service) => {
  const { api } = await http(service)
  const base = (await api('/resources')).roots.find((root) => root.role === 'imports').ref
  const flow = await api('/workflows/import', { base, native: opts.native })
  const batch = 'training.batch_size'
  const getTrain = (w) => w.nodes.find((n) => n.id === w.target)
  getTrain(flow).params[batch] = 2
  const button = (name) => page.getByRole('button', { name, exact: true })
  const run = button('预检并运行')
  const side = page.locator('.inspector [id="in-training.batch_size"]')
  const card = page.locator('.stage .block.train [data-param="training.batch_size"] input')
  const panel = page.locator('.training-panel [data-parameter="training.batch_size"] input')
  const posts = []
  page.on('request', (req) => {
    if (req.method() === 'POST' && /\/(checks|runs)$/.test(req.url()))
      posts.push([req.url().split('/').at(-1), getTrain(req.postDataJSON().flow).params[batch]])
  })
  await page.route('**/api/v1/runs', (route) =>
    route.request().method() === 'POST'
      ? route.fulfill({ status: 422, json: { error: { message: '测试拦截' } } })
      : route.continue(),
  )
  for (const design of ['classic', 'minimal']) {
    await page.emulateMedia({ reducedMotion: design === 'classic' ? 'reduce' : 'no-preference' })
    await page.evaluate(
      ({ flow, design }) => {
        localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(flow))
        localStorage.setItem('lp.canvas.design', design)
        localStorage.setItem('lp.canvas.theme', design === 'classic' ? 'light' : 'dark')
      },
      { flow, design },
    )
    await page.reload()
    await page.locator('.connection i.lit').waitFor()
    const before = posts.length
    const blocked = async (trigger = run) => {
      await trigger.click()
      await page.locator(':focus[aria-invalid="true"]').waitFor()
      assert.equal(await page.locator('dialog.check').count(), 0)
      assert.equal(posts.length, before)
    }
    await side.fill('5')
    await side.press('Tab')
    await page.locator('.stage').focus()
    await page.keyboard.press('Control+z')
    const redo = page.getByTitle('重做 (Ctrl Y)')
    assert.ok(await redo.isEnabled())
    await side.fill('0')
    await blocked()
    assert.equal(await side.inputValue(), '0')
    assert.equal(await card.inputValue(), '2')
    await blocked(button('预检'))
    await side.press('Escape')
    assert.equal(await side.inputValue(), '2')
    assert.equal(await side.getAttribute('aria-invalid'), null)
    await side.fill('0')
    await blocked()
    await side.press('Control+a')
    await side.press('2')
    await side.press('Tab')
    assert.equal(await side.getAttribute('aria-invalid'), null)
    assert.ok(await redo.isEnabled())
    for (const input of [side, card]) {
      for (const value of ['0', '65', '1.25']) {
        await input.fill(value)
        await blocked()
        assert.equal(await side.inputValue(), value)
        if (value === '1.25')
          assert.match(await page.locator('.inspector .field-rejection').innerText(), /整数/)
      }
    }
    await button('展开训练面板').click()
    await blocked()
    for (const value of ['0', '1.25', '65']) {
      await panel.fill(value)
      await panel.press('Enter')
      await blocked()
      assert.equal(await panel.inputValue(), value)
    }
    await panel.press('Escape')
    const panelDuration = page.locator('.training-panel [data-parameter="training.max_steps"] input')
    await panelDuration.fill('')
    await blocked()
    assert.equal(await panelDuration.inputValue(), '')
    await panelDuration.press('Escape')
    await button('返回画布').click()
    const duration = page.locator('.inspector [id="in-training.max_steps"]')
    const cardDuration = page.locator('.stage .block.train [data-param="training.max_steps"] input')
    await cardDuration.fill('')
    await blocked()
    await duration.press('Escape')
    await duration.fill('')
    await blocked()
    await duration.press('Escape')
    await side.fill('65')
    await blocked()
    await side.fill('3')
    await run.click()
    await waitUntil(() => posts.length >= before + 2, 15000)
    assert.deepEqual(posts.slice(before), [
      ['checks', 3],
      ['runs', 3],
    ])
    await page.locator('dialog.check').getByText('测试拦截').waitFor()
    await page.keyboard.press('Escape')
    await page.locator('dialog.check').waitFor({ state: 'detached' })
  }
  assert.equal((await api('/runs')).total, 0)
  console.log('PASS all parameter views block rejected edits, Esc restores and correction submits once')

  // Two tabs may share every graph id. Their rejected edits must not leak.
  const before = posts.length
  await side.fill('0')
  await side.press('Tab')
  const name = '同编号的独立工作流'
  const spare = { ...getTrain(flow), id: 'spare', y: getTrain(flow).y + 420 }
  await api('/library/save', {
    name,
    kind: 'workflow',
    payload: { ...flow, name, nodes: [...flow.nodes, spare], target: spare.id },
  })
  await page.keyboard.press('Control+o')
  const picker = page.locator('dialog.new-workflow')
  await picker.locator('.shelf-list').getByText(name, { exact: true }).dblclick()
  await picker.waitFor({ state: 'detached' })
  assert.equal(await page.locator('.page-tab').count(), 2)
  assert.equal(await side.getAttribute('aria-invalid'), null)
  const target = page.locator('.choose-target')
  assert.equal(await target.inputValue(), spare.id)
  await side.fill('65')
  await target.selectOption(flow.target)
  await button('预检').click()
  await page.locator('dialog.check .check-tag.ready').waitFor()
  await page.keyboard.press('Escape')
  await target.selectOption(spare.id)
  await run.click()
  await side.and(page.locator(':focus[aria-invalid="true"]')).waitFor()
  assert.equal(await side.inputValue(), '65')
  await page.locator('.page-tab').first().click()
  await run.click()
  await side.and(page.locator(':focus[aria-invalid="true"]')).waitFor()
  assert.equal(await side.inputValue(), '0')
  assert.deepEqual(posts.slice(before), [['checks', 2]])
  console.log('PASS rejected values are isolated across branches and tabs with identical graph ids')
}, opts)
