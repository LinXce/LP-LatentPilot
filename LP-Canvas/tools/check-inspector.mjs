import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { browser } from './chrome.mjs'

const chrome = await browser()
const index = pathToFileURL(resolve(process.env.LP_CANVAS_DIST || 'dist', 'index.html')).href
const errors = []
try {
  for (const [design, language, theme] of [
    ['classic', 'zh-CN', 'light'],
    ['minimal', 'en', 'dark'],
  ]) {
    const page = await chrome.newPage({ viewport: { width: 1370, height: 682 }, reducedMotion: 'reduce' })
    page.on('pageerror', (e) => errors.push(e.message))
    page.setDefaultTimeout(4000)
    await page.addInitScript(
      (prefs) => {
        for (const [key, value] of Object.entries(prefs)) localStorage.setItem('lp.canvas.' + key, value)
      },
      { design, language, theme },
    )
    await page.goto(index)
    await page.locator('.stage .train header strong').first().click()
    await page.evaluate(() => document.fonts.ready)
    const inspector = page.locator('.inspector')
    const search = inspector.locator('.filter input')
    const list = inspector.locator('.scroll')
    const context = await inspector.locator('.inspector-context').elementHandle()
    const before = await list.evaluate((el) => {
      el.scrollTop = 164
      return el.scrollTop
    })
    assert.ok(before > 0)
    await page.keyboard.press('Control+f')
    assert.ok(await search.evaluate((el) => el === document.activeElement))
    await search.fill('training.batch_size')
    const field = list.locator('[data-parameter="training.batch_size"]')
    assert.ok(
      await field.evaluate((el) => {
        const box = el.getBoundingClientRect(),
          sc = el.closest('.scroll').getBoundingClientRect()
        return box.top >= sc.top - 1 && box.bottom <= sc.bottom + 1
      }),
    )
    assert.equal(await list.locator('[data-parameter]').count(), 1)
    await search.dispatchEvent('keydown', { isComposing: true, key: 'Escape', bubbles: true })
    assert.equal(await search.inputValue(), 'training.batch_size')
    await search.press('Enter')
    assert.ok(await field.evaluate((el) => el.contains(document.activeElement)))
    await page.keyboard.press('Control+f')
    await page.keyboard.press('Escape')
    assert.equal(await search.inputValue(), '')
    assert.ok(await context.evaluate((el) => el.isConnected && getComputedStyle(el).display !== 'none'))
    assert.equal(await list.evaluate((el) => el.scrollTop), before)
    await search.fill('not.a.real.parameter')
    assert.equal(await list.locator('[data-parameter]').count(), 0)
    await inspector.locator('.filter button').click()
    assert.equal(await search.inputValue(), '')
    assert.ok(await search.evaluate((el) => el === document.activeElement))
    const library = page.locator('.library')
    const nodeSearch = library.locator('.filter input')
    await nodeSearch.fill('lora.rank')
    await nodeSearch.press('ArrowDown')
    await page.keyboard.press('Control+f')
    assert.ok(
      await nodeSearch.evaluate(
        (el) => el === document.activeElement && el.selectionEnd === el.value.length,
      ),
    )
    assert.equal(await search.inputValue(), '')
    await nodeSearch.press('Escape')
    assert.equal(await nodeSearch.inputValue(), '')
    await inspector.locator('.pane-title button:last-child').press('Enter')
    const open = page.locator('.expand-right')
    assert.ok(await open.evaluate((el) => el === document.activeElement))
    await page.keyboard.press('Control+f')
    assert.ok(await nodeSearch.evaluate((el) => el === document.activeElement), 'remaining pane search')
    await open.press('Enter')
    assert.ok(await search.evaluate((el) => el === document.activeElement))
    await page.setViewportSize({ width: 710, height: 682 })
    await open.waitFor()
    const left = page.locator('.expand-left')
    await left.press('Enter')
    await nodeSearch.fill('lora.rank')
    await nodeSearch.press('Escape')
    assert.equal(await nodeSearch.inputValue(), '')
    await nodeSearch.press('Escape')
    assert.ok(await left.evaluate((el) => el === document.activeElement))
    await open.press('Enter')
    await search.fill('model')
    await search.press('Escape')
    assert.equal(await search.inputValue(), '')
    await search.press('Escape')
    assert.ok(await open.evaluate((el) => el === document.activeElement))
    await page.setViewportSize({ width: 1370, height: 682 })
    await open.press('Enter')
    await inspector.locator('.expand-parameters').click()
    const other = page.locator('.training-panel .form-search input')
    await other.waitFor()
    await page.keyboard.press('Control+f')
    assert.ok(await other.evaluate((el) => el === document.activeElement))
    await page.close()
    console.log(
      'PASS first match in view, focus, IME, clear, restored scroll, foreground search',
      design,
      language,
    )
  }
  assert.deepEqual(errors, [])
} finally {
  await chrome.close()
}
