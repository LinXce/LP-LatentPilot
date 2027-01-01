import { withPage } from './with-engine.mjs'
import assert from 'node:assert/strict'
await withPage(async (page) => {
  const key = 'lp.canvas.workflow.v1'
  await page.waitForTimeout(540)
  const hidden = await page.evaluate((k) => {
    const w = JSON.parse(localStorage.getItem(k))
    const nodes = [],
      edges = []
    for (let j = 0; j < 100; j++) {
      nodes.push(
        ...w.nodes.map((n) => ({
          ...n,
          id: n.id + j,
          x: n.x + (j % 10) * 1030,
          y: n.y + Math.floor(j / 10) * 710,
        })),
      )
      edges.push(...w.edges.map((e) => ({ ...e, source: e.source + j, target: e.target + j })))
    }
    for (const n of nodes.filter((n) => ['model2', 'adapter2'].includes(n.id))) {
      n.group = 'test-pair'
      n.bundle = { name: 'Pair', compact: true, fields: [] }
    }
    nodes.push({
      id: 'total',
      kind: 'value',
      version: 1,
      x: 0,
      y: 490,
      params: { 'training.max_steps': 12 },
    })
    localStorage.setItem(
      k,
      JSON.stringify({
        ...w,
        nodes,
        edges,
        viewport: undefined,
        view: { x: 16, y: 34, zoom: 0.19 },
        target: 'train0',
      }),
    )
    const folded = nodes.find((n) => n.id === 'adapter2')
    return { x: folded.x + 42, y: folded.y + 48 }
  }, key)
  await page.reload()
  const tiny = (id) => page.locator('.tiny-hit[data-node="' + id + '"]')
  const r = await tiny('model0').boundingBox()
  const drag = async (x, y, x1, y1) => {
    await page.mouse.move(x, y)
    await page.mouse.down()
    await page.mouse.move(x1, y1, { steps: 10 })
    await page.mouse.up()
  }
  await page.locator('.raster').waitFor()
  await page.locator('.bundle[data-cluster="test-pair"]').waitFor()
  assert.equal(await tiny('adapter2').count(), 0)
  // A proxy owns the group. Hidden members must not leave pixels behind a
  // different hit target, even if they are inside the raster's overscan.
  const alpha = await page.locator('.raster').evaluate((canvas, point) => {
    const box = canvas.getBoundingClientRect()
    const origin = canvas.parentElement.getBoundingClientRect()
    const zoom = new DOMMatrix(canvas.parentElement.style.transform).a
    const ctx = canvas.getContext('2d')
    const read = (x, y) =>
      ctx.getImageData(
        ((x - box.left) * canvas.width) / box.width,
        ((y - box.top) * canvas.height) / box.height,
        1,
        1,
      ).data[3]
    const control = document.querySelector('.tiny-hit[data-node="adapter1"]').getBoundingClientRect()
    return [
      read(origin.left + point.x * zoom, origin.top + point.y * zoom),
      read(control.left + 8, control.top + 9),
    ]
  }, hidden)
  assert.equal(alpha[0], 0)
  assert.ok(alpha[1] > 0)
  await page.screenshot({ path: 'local/dense.png' })
  // The raster buffer outlives the settings page. A style change must repaint
  // existing pixels without requiring hover, pan or a new workflow.
  const raster = await page.locator('.raster').elementHandle()
  const pixels = () => raster.evaluate((el) => el.toDataURL())
  const classic = await pixels()
  for (const style of ['简约', '经典']) {
    await page.keyboard.press('Control+,')
    await page.getByRole('button', { name: style, exact: true }).click()
    await page.keyboard.press('Escape')
    await raster.waitForElementState('visible')
    assert.equal((await pixels()) === classic, style === '经典')
    assert.deepEqual(await tiny('model0').boundingBox(), r)
  }
  // At overview zoom, hit testing falls back to graph coordinates during pointer capture.
  const task = await tiny('train0').boundingBox()
  const total = await tiny('total').boundingBox()
  const sharedY = task.y + 23 * 0.19
  await page.mouse.click(task.x + 1, sharedY)
  assert.equal(await page.locator('.stage.linking').count(), 0)
  await page.mouse.move(total.x + 16, total.y + 8)
  const value = page.locator('.block[data-node=total] [data-pin=value]')
  await value.waitFor()
  const from = await value.boundingBox()
  await drag(from.x + from.width / 2, from.y + from.height / 2, task.x + 1, sharedY)
  const connected = page.locator('[data-edge="total:value:train0:value"]')
  await connected.waitFor({ state: 'attached' })
  await page.keyboard.press('Control+z')
  await connected.waitFor({ state: 'detached' })
  await drag(r.x + 11, r.y + 13, r.x + 36, r.y + 31)
  const after = await tiny('model0').boundingBox()
  assert.ok(Math.abs(after.x - r.x - 25) < 2)
  await page.keyboard.press('Control+z')
  await page.mouse.move(r.x + r.width / 2, r.y + 10)
  const pin = page.locator('.block[data-node=model0] [data-side=out]')
  await pin.waitFor()
  const start = await pin.boundingBox()
  const dest = await tiny('adapter1').boundingBox()
  await drag(start.x + start.width / 2, start.y + start.height / 2, dest.x + 1, dest.y + 68 * 0.19)
  await page.locator('[data-edge="model0:base:adapter1:base"]').waitFor({ state: 'attached' })
  assert.equal(await page.locator('[data-edge="model1:base:adapter1:base"]').count(), 0)
  await page.keyboard.press('Control+z')
  await page.locator('[data-edge="model1:base:adapter1:base"]').waitFor({ state: 'attached' })
  await page.mouse.move(r.x + 20, r.y + 20)
  await page.mouse.dblclick(r.x + 20, r.y + 20)
  await page.locator('.block.model:not(.compact)').first().waitFor()
  await page.locator('[id="in-components.base_model"]').waitFor()
  const map = await page.locator('.mini canvas').boundingBox()
  const old = await page.locator('.surface').getAttribute('style')
  await drag(map.x + 8, map.y + 5, map.x + 87, map.y + 40)
  assert.notEqual(await page.locator('.surface').getAttribute('style'), old)
  const big = await page.evaluate((k) => JSON.parse(localStorage.getItem(k)), key)
  big.nodes = big.nodes.filter((n) => n.id !== 'total')
  while (big.nodes.length < 1000) {
    big.nodes.push({
      ...big.nodes[0],
      id: 'extra-' + big.nodes.length,
      x: 30000,
      y: big.nodes.length * 230,
    })
  }
  big.view = { x: 16, y: 34, zoom: 0.19 }
  delete big.viewport
  await page
    .locator('input[type=file]')
    .first()
    .setInputFiles({
      name: 'limit.lpflow.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(big)),
    })
  await tiny('model0').waitFor()
  const verifyRaster = async (software) => {
    await page.waitForFunction((software) => {
      const canvas = document.querySelector('.raster')
      if (!canvas) return false
      const ctx = canvas.getContext('2d')
      const bounds = canvas.getBoundingClientRect()
      const stage = document.querySelector('.stage')
      const hit = document.querySelector('.tiny-hit[data-node="model0"]')?.getBoundingClientRect()
      if (
        !hit ||
        getComputedStyle(stage.querySelector('.surface')).willChange !== 'auto' ||
        Math.abs(bounds.width - stage.clientWidth - 400) > 0.1 ||
        Math.abs(bounds.height - stage.clientHeight - 400) > 0.1 ||
        ctx.getContextAttributes().willReadFrequently !== software
      )
        return false
      const x = ((hit.left + hit.width / 2 - bounds.left) * canvas.width) / bounds.width
      const y = ((hit.top + hit.height / 2 - bounds.top) * canvas.height) / bounds.height
      return ctx.getImageData(x, y, 1, 1).data[3] > 0
    }, software)
  }
  await verifyRaster(true)
  await page.mouse.move(r.x + 5, r.y + 10)
  await page.mouse.wheel(0, -21)
  await page.waitForFunction(
    () => new DOMMatrix(getComputedStyle(document.querySelector('.surface')).transform).a > 0.196,
  )
  await verifyRaster(true)
  await page.setViewportSize({ width: 1920, height: 1200 })
  await verifyRaster(false)
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  const crossing = await page.locator('.stage').evaluate(async (stage) => {
    const surface = stage.querySelector('.surface')
    const frame = () => new Promise(requestAnimationFrame)
    const scale = () => new DOMMatrix(surface.style.transform).a
    const initial = scale()
    const box = stage.getBoundingClientRect()
    async function zoom(to) {
      stage.dispatchEvent(
        new WheelEvent('wheel', {
          deltaY: Math.log(scale() / to) / 0.009,
          ctrlKey: true,
          clientX: box.x + 42,
          clientY: box.y + 36,
          cancelable: true,
        }),
      )
      await frame()
    }
    await zoom(0.4)
    await zoom(0.49)
    const selected = stage.querySelectorAll('.block.compact.chosen').length
    await zoom(0.41)
    await frame()
    const interrupted = stage.querySelectorAll('.block:not(.compact)').length
    await zoom(0.49)
    await frame()
    await frame()
    const active = [...stage.querySelectorAll('.block:not(.folded)')]
    const missing = active.filter((n) => n.querySelectorAll('.card-detail:not([inert])').length !== 1)
    await zoom(0.4)
    await zoom(initial)
    return { selected, interrupted, count: active.length, missing: missing.map((n) => n.dataset.node) }
  })
  assert.ok(crossing.count > 24, JSON.stringify(crossing))
  assert.equal(crossing.selected, 0)
  assert.equal(crossing.interrupted, 0)
  assert.deepEqual(crossing.missing, [])
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await verifyRaster(false)
  console.log('PASS rapid overview reversals, selected card priority and complete fields within two frames')
  await page.setViewportSize({ width: 1440, height: 900 })
  await verifyRaster(true)
  await tiny('model0').focus()
  await page.keyboard.press('Enter')
  const baseInput = page.locator('[id="in-components.base_model"]')
  await baseInput.waitFor()
  await page.locator('.entry[data-kind=output] .choice-add').click()
  await page.locator('.toast').filter({ hasText: '超出' }).waitFor()
  assert.ok(await baseInput.isVisible(), 'capacity rejection must keep the selected node')
  assert.match(await page.locator('.bar').innerText(), /1000 个节点/)
  console.log(
    'PASS dense raster drag, pin replacement, undo, double click, overview pan, Enter and capacity',
  )
})
