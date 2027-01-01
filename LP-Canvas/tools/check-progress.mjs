import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'

await withPage(async (page) => {
  let progress
  let polls = 0
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await page.route('**/api/v1/checks', (route) => route.fulfill({ json: { id: 'motion' } }))
  await page.route('**/api/v1/checks/motion', (route) => {
    polls++
    return route.fulfill({ json: { id: 'motion', state: 'checking', scope: 'train', progress } })
  })
  await page.locator('.topbar .primary').click()
  const bar = page.getByRole('progressbar', { name: '本地文件校验进度' })
  await bar.waitFor()
  assert.equal(await bar.getAttribute('aria-valuenow'), null)
  const scan = await bar.evaluate(async (el) => {
    const animation = el.getAnimations({ subtree: true })[0]
    const x = () => new DOMMatrixReadOnly(getComputedStyle(el, '::after').transform).m41
    const start = performance.now()
    const samples = new Set()
    while (performance.now() - start < 1050) {
      await new Promise(requestAnimationFrame)
      samples.add(Math.round(x() * 10))
    }
    return {
      positions: samples.size,
      stable: el.getAnimations({ subtree: true })[0] === animation,
      direction: animation.effect.getTiming().direction,
      width: el.clientWidth,
    }
  })
  assert.ok(polls >= 2 && scan.positions > 8 && scan.stable)
  assert.equal(scan.direction, 'alternate')
  const dialog = page.getByRole('dialog', { name: '训练预检' })
  await dialog.screenshot({ path: 'local/preflight-scanning.png' })
  const scanBox = await bar.boundingBox()
  progress = { file: 'first.safetensors', bytes: 25, total: 100 }
  await page.locator('.check-progress[aria-valuenow="25"]').waitFor()
  const fill = bar.locator('i')
  const scale = () => fill.evaluate((el) => new DOMMatrixReadOnly(getComputedStyle(el).transform).a)
  await page.waitForFunction(() => {
    const el = document.querySelector('.check-progress i')
    return Math.abs(new DOMMatrixReadOnly(getComputedStyle(el).transform).a - 0.25) < 0.001
  })
  assert.deepEqual(await bar.boundingBox(), scanBox)
  progress = { file: 'diffusion-model-'.repeat(8) + '00002-of-00012.safetensors', bytes: 75, total: 100 }
  await page.locator('.check-progress[aria-valuenow="75"]').waitFor()
  const transition = await fill.evaluate(async (el) => {
    const values = []
    const start = performance.now()
    while (performance.now() - start < 620) {
      await new Promise(requestAnimationFrame)
      values.push(new DOMMatrixReadOnly(getComputedStyle(el).transform).a)
    }
    return values
  })
  assert.ok(transition.some((v) => v > 0.25 && v < 0.75))
  assert.ok(transition.every((v, i) => v >= 0.25 && v <= 0.75 && (!i || v >= transition[i - 1])))
  assert.equal(await scale(), 0.75)
  assert.deepEqual(await bar.boundingBox(), scanBox)
  assert.match(await dialog.locator('.reading').innerText(), /已读取 75 B \/ 100 B/)
  assert.equal(await dialog.locator('.reading > :first-child').getAttribute('title'), progress.file)
  assert.equal(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth), true)
  await page.locator('html').evaluate((el) => (el.dataset.theme = 'dark'))
  await dialog.screenshot({ path: 'local/preflight-verified.png' })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  progress = { file: 'last.safetensors', bytes: 100, total: 100 }
  await page.locator('.check-progress[aria-valuenow="100"]').waitFor()
  assert.equal(await scale(), 1)
  progress = undefined
  await page.locator('.check-progress.scanning').waitFor()
  assert.equal(await bar.evaluate((el) => el.getAnimations({ subtree: true }).length), 0)
  await page.keyboard.press('Escape')
  await bar.waitFor({ state: 'detached' })
  console.log('PASS continuous scan, interpolation between files, reduced motion and close', scan)
})
