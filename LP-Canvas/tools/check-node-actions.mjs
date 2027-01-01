import { withPage } from './with-engine.mjs'
import assert from 'node:assert/strict'
import catalog from '../src/catalog.json' with { type: 'json' }

await withPage(async (page) => {
  const library = page.locator('.library')
  const first = library.locator('[data-kind=model]')
  const name = first.locator('.choice-name')
  const plus = first.locator('.choice-add')
  const search = page.getByPlaceholder('搜索节点', { exact: true })
  const count = () => page.locator('.block').count()
  const bar = () => page.locator('.bar').innerText()
  const graph = () => page.evaluate(() => localStorage.getItem('lp.canvas.workflow.v1'))
  const initial = await count()
  const selected = page.locator('.block.chosen')
  await page.waitForTimeout(500)
  const before = await graph()
  assert.equal(initial, 8)
  assert.equal(await selected.getAttribute('data-node'), 'train')
  assert.equal(await library.locator('.choice-add').count(), Object.keys(catalog.capabilities.nodes).length)
  assert.equal(await library.locator('[data-kind=norm_kernel] .choice-add').count(), 1)
  assert.equal(await plus.getAttribute('aria-label'), '添加底模组件')
  await name.dblclick()
  await name.locator('svg').click()
  await first.locator('.node-note').waitFor()
  await page.keyboard.press('Delete')
  await page.keyboard.press('Shift+Delete')
  await page.keyboard.press('Alt+Backspace')
  assert.equal(await count(), initial)
  assert.equal(await selected.getAttribute('data-node'), 'train')
  assert.equal(await graph(), before)
  assert.deepEqual(await first.locator('.ports').first().locator('span').allTextContents(), [
    'DiT',
    '文本编码器',
    '分词器',
    'VAE',
  ])
  const describe = await name.getAttribute('aria-describedby')
  assert.equal(describe, await first.locator('.node-note').getAttribute('id'))
  await page.screenshot({ path: 'local/preview-node.png' })
  await name.click()
  await search.fill('model.root')
  await search.dispatchEvent('keydown', { key: 'Enter', isComposing: true, bubbles: true })
  assert.equal(await library.locator('.node-note').count(), 0)
  await search.press('Enter')
  await first.locator('.node-note').waitFor()
  assert.equal(await count(), initial)
  assert.equal(await name.evaluate((n) => n === document.activeElement), true)
  await page.keyboard.press('Tab')
  assert.equal(await plus.evaluate((n) => n === document.activeElement), true)
  await page.keyboard.down('Enter')
  await page.keyboard.down('Enter')
  await page.keyboard.up('Enter')
  assert.equal(await count(), initial + 1)
  await page.keyboard.press('Control+z')
  assert.equal(await count(), initial)
  await search.fill('')
  await search.press('ArrowDown')
  assert.equal(await name.evaluate((n) => n === document.activeElement), true)
  await page.keyboard.press('ArrowDown')
  assert.equal(await page.evaluate(() => document.activeElement.closest('.entry').dataset.kind), 'new_lora')
  await plus.dblclick()
  assert.equal(await count(), initial + 1)
  await page.keyboard.press('Control+z')
  assert.equal(await count(), initial)
  await page.locator('.stage').evaluate((stage) => {
    for (const kind of ['', 'unknown', 'constructor']) {
      const dataTransfer = new DataTransfer()
      dataTransfer.setData('text/plain', 'model')
      if (kind) dataTransfer.setData('lp-kind', kind)
      stage.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer }))
    }
  })
  assert.equal(await count(), initial)
  assert.equal(await page.getByText('找不到该节点').count(), 0)
  await name.dragTo(page.locator('.stage'), { targetPosition: { x: 180, y: 90 } })
  assert.ok((await bar()).includes(initial + 1 + ' 个节点'))
  await page.keyboard.press('Control+z')
  assert.equal(await count(), initial)
  await page.locator('.stage').focus()
  await page.keyboard.press('Space')
  const menu = page.locator('.port-menu')
  const query = menu.locator('input')
  const entries = (el) => el.locator('.entry').evaluateAll((list) => list.map((e) => e.dataset.kind))
  assert.deepEqual(await entries(menu), await entries(library))
  assert.equal(await menu.locator('h4').count(), await library.locator('button.group').count())
  await query.fill('底模组件')
  await query.dispatchEvent('keydown', { key: 'Escape', isComposing: true, bubbles: true })
  assert.equal(await menu.count(), 1)
  await query.press('Enter')
  await menu.locator('.node-note').waitFor()
  assert.equal(await count(), initial)
  await page.screenshot({ path: 'local/preview-picker.png' })
  await page.keyboard.press('Escape')
  await menu.waitFor({ state: 'detached' })
  await page.locator('.stage').focus()
  await page.keyboard.press('Space')
  await menu.locator('.choice-name').first().click()
  assert.equal(await count(), initial)
  await menu.locator('.choice-add').first().click()
  assert.equal(await count(), initial + 1)
  assert.equal(await menu.count(), 0)
  await page.keyboard.press('Control+z')
  // Adding at the same canvas centre repeatedly must preserve the old graph
  // and leave the new card clickable, including the paired sampling nodes.
  const sequence = ['state', 'weights', 'checkpoint', 'sample', 'int8_kernel', 'output', 'train']
  const original = await page.locator('.block').evaluateAll((nodes) => nodes.map((n) => n.style.transform))
  for (const kind of sequence) {
    await library.locator('[data-kind="' + kind + '"] .choice-add').click()
    const unobstructed = await selected.evaluate((el) => {
      const a = el.getBoundingClientRect()
      const frame = el.closest('.stage').getBoundingClientRect()
      if (a.left < frame.left || a.top < frame.top || a.right > frame.right || a.bottom > frame.bottom)
        return false
      return [...document.querySelectorAll('.block, .hud')].every((other) => {
        if (other === el) return true
        const b = other.getBoundingClientRect()
        return !b.width || b.left >= a.right || b.right <= a.left || b.top >= a.bottom || b.bottom <= a.top
      })
    })
    assert.ok(unobstructed, kind + ' must stay visible above the canvas controls')
  }
  assert.equal(await count(), initial + sequence.length + 1)
  for (const _ of sequence) await page.keyboard.press('Control+z')
  assert.deepEqual(
    await page.locator('.block').evaluateAll((nodes) => nodes.map((n) => n.style.transform)),
    original,
  )
  await page.setViewportSize({ width: 375, height: 720 })
  await page.locator('.stage').evaluate((stage) => {
    const r = stage.getBoundingClientRect()
    stage.dispatchEvent(
      new MouseEvent('contextmenu', {
        bubbles: true,
        cancelable: true,
        clientX: r.left + 4,
        clientY: r.top + 4,
      }),
    )
  })
  // The button to reopen the library is directly behind this corner.
  await menu.locator('.filter').click({ position: { x: 15, y: 16 } })
  assert.equal(await query.evaluate((el) => document.activeElement === el), true)
  await query.press('Escape')
  await menu.waitFor({ state: 'detached' })
  await page.getByTitle('打开节点库').click()
  const choices = library.locator('.choice-name')
  for (const node of await choices.all()) {
    await node.click()
    const note = library.locator('.node-note')
    await note.waitFor()
    assert.ok(
      await note.evaluate((el) =>
        [el, ...el.querySelectorAll('.ports, .ports span')].every(
          (item) => item.scrollWidth <= item.clientWidth + 1,
        ),
      ),
    )
  }
  await page.keyboard.press('Escape')
  assert.equal(await library.locator('.node-note').count(), 0)
  await name.click()
  await first.locator('.node-note').waitFor()
  assert.equal(await library.evaluate((n) => n.scrollWidth <= n.clientWidth + 1), true)
  assert.equal(await count(), initial)
  await plus.click()
  assert.equal(await library.count(), 0)
  await page.waitForFunction(
    (count) => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1') || '{}').nodes?.length === count,
    initial + 1,
  )
  console.log(
    'PASS name preview, IME, focus, independent plus, double-click prevention, drag, quick menu, undo, narrow layout',
  )
})
