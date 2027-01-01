import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { browser } from './chrome.mjs'

// Exercise the real offline bundle. A motion-disabled service fixture alone
// cannot catch an interrupted transition or a delayed pointer callback.
const chrome = await browser()
const index = pathToFileURL(resolve(process.env.LP_CANVAS_DIST || 'dist', 'index.html')).href
const errors = []
try {
  const page = await chrome.newPage({
    viewport: { width: 1512, height: 930 },
    reducedMotion: 'no-preference',
  })
  page.on('pageerror', (e) => errors.push(e.message))
  page.setDefaultTimeout(5000)
  await page.goto(index)
  const stage = page.locator('.stage'),
    surface = page.locator('.surface')
  const card = stage.locator('.block[data-node=model]')
  const zoom = () => surface.evaluate((el) => new DOMMatrix(el.style.transform).a)
  const undo = page.getByTitle('撤销 (Ctrl Z)', { exact: true })
  const frames = (count = 3) =>
    page.evaluate(async (count) => {
      for (let n = 0; n < count; n++) await new Promise(requestAnimationFrame)
    }, count)
  await card.waitFor()
  await page.evaluate(() => document.fonts.ready)
  const original = await zoom()
  await card.locator('header strong').click({ button: 'right' })
  const context = page.locator('.node-context')
  await context.waitFor()
  assert.equal(await context.locator('button:enabled').count(), 0)
  assert.ok(await context.evaluate((el) => el === document.activeElement))
  await page.keyboard.press('Escape')
  await context.waitFor({ state: 'detached' })
  assert.ok(await card.evaluate((el) => el.contains(document.activeElement)))
  console.log('PASS disabled offline commands still accept Escape and return focus')
  const hud = stage.locator('.hud.tools')
  const enlarge = hud.getByRole('button', { name: '放大' })
  const fit = hud.getByTitle('适应视图 (F)')
  await hud.getByRole('button', { name: '框选', exact: true }).click()
  assert.equal(await stage.locator('.tools [aria-pressed=true]').getAttribute('aria-label'), '框选')
  await hud.getByRole('button', { name: '平移' }).click()
  assert.equal(await stage.locator('.tools [aria-pressed=true]').getAttribute('aria-label'), '平移')
  const samples = await enlarge.evaluate(async (button) => {
    const surface = document.querySelector('.surface')
    button.click()
    button.click()
    const values = []
    for (let i = 0; i < 18; i++) {
      await new Promise(requestAnimationFrame)
      values.push(new DOMMatrix(surface.style.transform).a)
    }
    return values
  })
  assert.ok(new Set(samples).size > 1, 'explicit navigation should animate')
  assert.ok(
    samples.every((value, i) => !i || value >= samples[i - 1]),
    'no jump back between clicks',
  )
  assert.ok(Math.abs((await zoom()) - original * 1.44) < 1e-5)
  await hud.getByTitle('恢复 100%').click()
  await page.waitForFunction(
    () => new DOMMatrix(document.querySelector('.surface').style.transform).a === 1,
  )
  await fit.click()
  await page.waitForFunction(
    (initial) =>
      Math.abs(new DOMMatrix(document.querySelector('.surface').style.transform).a - initial) < 1e-5,
    original,
  )

  const reads = await stage.evaluate(async (el) => {
    const rect = el.getBoundingClientRect()
    const origin = el.getBoundingClientRect
    let n = 0
    el.getBoundingClientRect = () => {
      n++
      return origin.call(el)
    }
    try {
      for (let i = 0; i < 75; i++)
        el.dispatchEvent(
          new PointerEvent('pointermove', {
            clientX: rect.left + i,
            clientY: rect.top + 5,
            bubbles: true,
            pointerId: 1,
          }),
        )
      await new Promise(requestAnimationFrame)
      const idle = n
      n = 0
      for (let i = 0; i < 6; i++) {
        const event = new WheelEvent('wheel', {
          deltaY: -8,
          clientX: rect.left + 255,
          clientY: rect.top + 135,
          bubbles: true,
          cancelable: true,
        })
        el.dispatchEvent(event)
        if (!event.defaultPrevented) throw Error('wheel should be consumed by the canvas')
        await Promise.resolve()
      }
      await new Promise(requestAnimationFrame)
      return { idle, burst: n }
    } finally {
      delete el.getBoundingClientRect
    }
  })
  assert.deepEqual(reads, { idle: 0, burst: 1 })
  assert.ok(Math.abs((await zoom()) - original * Math.exp(0.096)) < 1e-5)
  const transition = await stage.evaluate(async (el) => {
    const surface = el.querySelector('.surface')
    const model = () => el.querySelector('[data-node=model]')
    const { left, top, width, height } = model().getBoundingClientRect()
    async function scale(to) {
      const from = new DOMMatrix(surface.style.transform).a
      el.dispatchEvent(
        new WheelEvent('wheel', {
          ctrlKey: true,
          deltaY: Math.log(from / to) / 0.009,
          clientX: left + width / 2,
          clientY: top + height / 2,
          cancelable: true,
        }),
      )
      await new Promise(requestAnimationFrame)
    }
    await scale(0.62)
    await scale(0.38)
    const leaving = model().querySelector('.card-detail')
    const safe = !leaving || leaving.inert
    await scale(0.62)
    const details = model().querySelector('.card-detail:not([inert])')
    const animated = !!details?.getAnimations().length
    await scale(0.38)
    await scale(0.62)
    await Promise.allSettled(
      model()
        .getAnimations({ subtree: true })
        .map((a) => a.finished),
    )
    return { safe, animated, visible: model().querySelectorAll('.card-detail').length }
  })
  assert.deepEqual(transition, { safe: true, animated: true, visible: 1 })
  console.log('PASS reversing card transitions, inert hidden fields and a single live editor')
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await fit.click()
  assert.ok(Math.abs((await zoom()) - original) < 1e-5)
  await frames()
  assert.equal(await page.evaluate(() => document.getAnimations().length), 0)
  console.log('PASS rapid zoom, continuous wheel input, idle cost, fit and reduced motion')

  const originalCard = await card.boundingBox()
  const x = originalCard.x + originalCard.width * 0.35,
    y = originalCard.y + 9
  const press = async () => {
    await page.mouse.move(x, y)
    await page.mouse.down()
  }
  const preview = async (offset, action) =>
    stage.evaluate(
      (el, { x, y, offset, action }) => {
        const pointer = (event, dx) =>
          el.dispatchEvent(
            new PointerEvent(event, {
              bubbles: true,
              pointerId: 1,
              pointerType: 'mouse',
              isPrimary: true,
              buttons: event === 'pointerup' ? 0 : 1,
              clientX: x + dx,
              clientY: y,
            }),
          )
        pointer('pointermove', offset)
        if (action === 'blur') window.dispatchEvent(new Event('blur'))
        else if (action === 'lost') el.releasePointerCapture(1)
        else if (action === 'release') pointer('pointerup', offset + 20)
      },
      { x, y, offset, action },
    )
  for (const interrupt of ['blur', 'lost', 'return']) {
    await press()
    // The browser applies a pending pointer capture at its next native event.
    // Release an established capture, not one still waiting for gotpointercapture.
    if (interrupt === 'lost') {
      await page.mouse.move(x + 12, y + 1)
      await page.mouse.move(x + 19, y + 2)
      assert.ok(await stage.evaluate((el) => el.hasPointerCapture(1)))
    }
    await preview(37, interrupt)
    if (interrupt === 'lost') await page.mouse.move(x + 23, y + 9)
    await page.mouse.up()
    await frames()
    assert.deepEqual(await card.boundingBox(), originalCard, interrupt)
    assert.ok(await undo.isDisabled(), interrupt + ' must not dirty the draft')
  }
  await press()
  await preview(29, 'release')
  await page.mouse.up()
  await frames()
  const moved = await card.boundingBox()
  assert.ok(Math.abs(moved.x - originalCard.x - 49) < 1.2, 'release position must win over queued input')
  await undo.click()
  await frames()
  assert.deepEqual(await card.boundingBox(), originalCard)
  assert.ok(await undo.isDisabled())
  console.log(
    'PASS pending preview, lost capture, blur, no-op drag, final pointer coordinates and single undo',
  )
  await page.waitForFunction(() => !document.querySelector('.stage.interacting'))
  assert.equal(
    await page.locator('.pane.library').evaluate((el) => getComputedStyle(el).willChange),
    'auto',
  )
  assert.equal(await surface.evaluate((el) => getComputedStyle(el).willChange), 'auto')
  const session = await page.context().newCDPSession(page)
  await session.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 })
  const area = await stage.boundingBox()
  const touch = (type, ...contacts) =>
    session.send('Input.dispatchTouchEvent', {
      type,
      touchPoints: contacts.map(([id, x, y]) => ({ id, x: area.x + x, y: area.y + y })),
    })
  const transform = () =>
    surface.evaluate((node) => {
      const m = new DOMMatrix(node.style.transform)
      return { zoom: m.a, x: m.e, y: m.f }
    })
  const initial = await transform()
  await touch('touchStart', [1, 175, 12])
  await touch('touchStart', [1, 175, 12], [2, 375, 12])
  await touch('touchMove', [1, 130, 37], [2, 430, 37])
  await frames()
  const pinch = await transform()
  assert.ok(Math.abs(initial.zoom * 1.5 - pinch.zoom) < 0.0001)
  assert.ok(Math.abs((initial.x - 275) * 1.5 + 280 - pinch.x) < 0.1)
  assert.ok(Math.abs((initial.y - 12) * 1.5 + 37 - pinch.y) < 0.1)
  await touch('touchEnd', [1, 130, 37])
  await touch('touchMove', [2, 460, 55])
  await touch('touchEnd')
  await frames()
  const panned = await transform()
  assert.equal(panned.zoom, pinch.zoom)
  assert.ok(Math.abs(panned.x - pinch.x - 30) < 0.1 && Math.abs(panned.y - pinch.y - 18) < 0.1)
  assert.ok(await undo.isDisabled())
  await session.send('Emulation.setTouchEmulationEnabled', { enabled: false })
  await session.detach()
  console.log('PASS pinch zoom, moving anchor and one-finger continuation')
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  const create = page.locator('.rail-new')
  const rect = await create.boundingBox()
  await page.mouse.move(rect.x + 1, rect.y + rect.height / 2)
  await page.mouse.down()
  await create.evaluate((el) =>
    Promise.all(el.getAnimations({ subtree: true }).map((animation) => animation.finished.catch(() => {}))),
  )
  assert.deepEqual(await create.boundingBox(), rect)
  await page.mouse.up()
  const dialog = page.locator('dialog.new-workflow[open]')
  await dialog.waitFor()
  await dialog.evaluate((node) => Promise.all(node.getAnimations().map((a) => a.finished)))
  const box = await dialog.boundingBox()
  const inside = [box.x + 115, box.y + 26],
    outside = [box.x + 80, box.y - 30]
  for (const [from, to] of [
    [inside, outside],
    [outside, inside],
    [outside, [box.x + 200, box.y - 30]],
  ]) {
    await page.mouse.move(...from)
    await page.mouse.down()
    await page.mouse.move(...to, { steps: 3 })
    await page.mouse.up()
    assert.equal(await dialog.count(), 1, 'a drag is not a backdrop click')
  }
  await page.mouse.click(14, 12)
  await dialog.waitFor({ state: 'detached' })
  await create.click()
  await dialog.waitFor()
  await page.keyboard.press('Escape')
  await dialog.waitFor({ state: 'detached' })
  console.log('PASS modal edge drags, backdrop tap and Escape')

  for (const [side, button] of [
    ['library', '.expand-left'],
    ['inspector', '.expand-right'],
  ]) {
    const state = await page.evaluate(
      async ({ side, button }) => {
        const pane = document.querySelector('.pane.' + side)
        const stage = document.querySelector('.stage')
        const area = () => {
          const rect = stage.getBoundingClientRect()
          return [rect.x, rect.width, document.querySelector(button)?.getBoundingClientRect().x]
        }
        const start = area()
        pane.querySelector('.pane-title button:last-child').click()
        await new Promise(requestAnimationFrame)
        const first = area()
        const blocked = pane.inert
        return { start, first, blocked }
      },
      { side, button },
    )
    assert.ok(state.blocked)
    await page.locator('.pane.' + side).waitFor({ state: 'detached' })
    const final = await stage.boundingBox()
    assert.ok(final.width > state.start[1])
    const open = page.locator(button)
    assert.deepEqual(state.first, [final.x, final.width, (await open.boundingBox()).x])
    await open.press('Enter')
    assert.equal(await page.locator('.pane.' + side + ':not([inert])').count(), 1)
    assert.ok(await page.evaluate((side) => document.activeElement.closest('.pane.' + side) !== null, side))
  }
  console.log('PASS one-step pane layout, inert during leave and keyboard reopen')
  const queue = page.locator('.panel-toggle')
  const runPanel = page.locator('.run-panel')
  const fullHeight = (await stage.boundingBox()).height
  for (const expanded of [false, true]) {
    await queue.click()
    if (expanded) await runPanel.locator('.resize-monitor').click()
    const exit = await runPanel.evaluate(async (panel) => {
      await Promise.all(panel.getAnimations().map((a) => a.finished.catch(() => {})))
      const before = panel.getBoundingClientRect().height
      const close = panel.querySelector('.resize-monitor').nextElementSibling
      close.focus()
      close.click()
      await new Promise(requestAnimationFrame)
      return {
        blocked: panel.inert,
        before,
        after: panel.getBoundingClientRect().height,
        editor: document.querySelector('.stage').getBoundingClientRect().height,
      }
    })
    assert.ok(exit.blocked, 'fading panel is inert')
    assert.equal(exit.editor, fullHeight, 'no intermediate half-height stage')
    assert.ok(Math.abs(exit.before - exit.after) < 1, 'no jump to half-screen on dismiss')
    assert.ok(await queue.evaluate((el) => el === document.activeElement))
    await runPanel.waitFor({ state: 'detached' })
    assert.equal((await stage.boundingBox()).height, fullHeight)
  }
  console.log('PASS immediate editor layout and focus when dismissing either monitor size')
  // Interrupt the closing animation before the next paint.
  await queue.click()
  await queue.evaluate(async (button) => {
    button.click()
    await new Promise(requestAnimationFrame)
    button.click()
  })
  await frames()
  assert.equal(await runPanel.count(), 1)
  assert.ok(await runPanel.evaluate((panel) => !panel.inert))
  await queue.click()
  await runPanel.waitFor({ state: 'detached' })
  assert.equal((await stage.boundingBox()).height, fullHeight)
  console.log('PASS rapid queue reopen leaves one interactive panel')
  const toggle = page.locator('.rail-toggle')
  const railGeometry = await toggle.evaluate(async (btn) => {
    const width = (selector) => document.querySelector(selector).getBoundingClientRect().width
    const initial = width('.studio')
    const changes = []
    for (let i = 0; i < 2; i++) {
      btn.click()
      await new Promise(requestAnimationFrame)
      const first = width('.studio')
      const rail = document.querySelector('.nav-rail')
      await Promise.all(rail.getAnimations().map((a) => a.finished))
      changes.push([first, width('.studio')])
    }
    return { initial, changes }
  })
  assert.ok(railGeometry.changes[0][0] > railGeometry.initial)
  for (const [first, last] of railGeometry.changes) assert.equal(first, last)
  assert.equal(railGeometry.changes[1][1], railGeometry.initial)
  await toggle.press('End')
  assert.ok(await page.locator('.settings-trigger').evaluate((el) => el === document.activeElement))
  await page.keyboard.press('Home')
  assert.ok(await toggle.evaluate((el) => el === document.activeElement))
  console.log('PASS stable workspace width throughout rail animations and keyboard traversal')
  await page.setViewportSize({ width: 320, height: 568 })
  await page.locator('.nav-anchor.folded').waitFor()
  await toggle.press('Enter')
  await page.locator('.nav-anchor.overlay').waitFor()
  await page.keyboard.press('ArrowDown')
  assert.ok(await create.evaluate((el) => el === document.activeElement))
  await page.keyboard.press('Escape')
  await page.locator('.nav-anchor.folded').waitFor()
  assert.ok(await toggle.evaluate((el) => el === document.activeElement))
  await page.locator('.settings-trigger').click()
  await page.getByRole('button', { name: 'English', exact: true }).click()
  await page.locator('html[lang="en"]').waitFor()
  const tabs = page.locator('.settings-page [role=tab]')
  assert.ok(
    await tabs.evaluateAll(
      (items) =>
        items.length === 5 &&
        items.every((item) => {
          const r = item.getBoundingClientRect()
          return r.left >= 0 && r.right <= innerWidth && item.scrollWidth <= item.clientWidth + 1
        }),
    ),
  )
  await tabs.first().focus()
  await page.keyboard.press('End')
  assert.equal(await tabs.last().getAttribute('aria-selected'), 'true')
  assert.ok(await tabs.last().evaluate((tab) => document.activeElement === tab))
  console.log('PASS stable press target, narrow English settings and keyboard navigation')
  await page.locator('.return-board').click()
  await page.setViewportSize({ width: 1480, height: 904 })
  await stage.focus()
  await page.keyboard.press('Space')
  const picker = page.locator('.port-menu')
  const pickerInput = picker.locator('input')
  await pickerInput.waitFor()
  const headings = await picker.locator('h4').allTextContents()
  assert.ok(headings.length > 1 && headings.every((name) => !/\p{Script=Han}/u.test(name)))
  await pickerInput.fill('lora.rank')
  await pickerInput.press('Enter')
  await picker.locator('.node-note').waitFor()
  await page.keyboard.press('Control+f')
  assert.ok(
    await pickerInput.evaluate(
      (el) => document.activeElement === el && el.selectionEnd === el.value.length,
    ),
  )
  await page.setViewportSize({ width: 320, height: 426 })
  await frames()
  assert.ok(
    await picker.evaluate((el) => {
      const r = el.getBoundingClientRect(),
        s = el.closest('.stage').getBoundingClientRect()
      return r.right <= s.right && r.left >= s.left && r.top >= s.top && r.bottom <= s.bottom
    }),
  )
  await pickerInput.press('Escape')
  await picker.waitFor({ state: 'detached' })
  assert.ok(await stage.evaluate((el) => el === document.activeElement))
  console.log('PASS translated quick-add groups, scoped search, resize and Escape focus')
  const activeTab = page.locator('.page-tab[aria-selected=true]')
  await activeTab.focus()
  await page.keyboard.down('Delete')
  await page.locator('.blank-graph').waitFor()
  assert.ok(await activeTab.evaluate((tab) => document.activeElement === tab))
  const focused = await activeTab.elementHandle()
  await page.keyboard.down('Delete')
  await page.keyboard.up('Delete')
  assert.ok(await focused.evaluate((tab) => tab.isConnected && tab === document.activeElement))
  console.log('PASS tab focus after Delete and key repeat protection')
  assert.deepEqual(errors, [])
} finally {
  await chrome.close()
}
