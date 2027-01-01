// Standalone check after tools/handbook/render.py. No service, model or network.
import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { browser } from './chrome.mjs'

const read = (file) => JSON.parse(readFileSync(file, 'utf8'))
const catalog = read('src/catalog.json')
const version = catalog.capabilities.engine_version
const url = pathToFileURL(resolve('../local/LP-LatentPilot-' + version + '-使用手册.html')).href
const dir = 'src/i18n/en/'
const english = Object.assign(
  {},
  ...readdirSync(dir)
    .filter((n) => n.endsWith('.json'))
    .map((n) => read(dir + n)),
)
const titles = Object.values(catalog.capabilities.nodes).map((n) => n.title)
const chrome = await browser()
try {
  const page = await chrome.newPage({ offline: true, viewport: { width: 1220, height: 780 } })
  const errors = []
  page.setDefaultTimeout(5000)
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('request', (req) => {
    if (req.url() !== url) errors.push(req.url())
  })
  await page.goto(url)
  assert.equal(await page.locator('body').getAttribute('data-canvas'), read('package.json').version)
  const broken = await page.locator('[data-alt]').evaluateAll((els) =>
    els
      .filter((el) => {
        const other = document.getElementById(el.dataset.alt)
        return (
          !other ||
          other.dataset.alt !== el.id ||
          other.dataset.field !== el.dataset.field ||
          other.closest('article').lang === el.closest('article').lang
        )
      })
      .map((el) => el.id),
  )
  assert.deepEqual(broken, [])
  const fields = await page
    .locator('#nodes [data-field]')
    .evaluateAll((els) => els.map((e) => e.dataset.field))
  assert.ok(fields.includes('training.learning_rate'))
  for (const en of [false, true]) {
    if (en) await page.locator('#language').click()
    const lang = en ? 'en' : 'zh-CN'
    await page.locator('html[lang="' + lang + '"]').waitFor()
    const names = titles.map((t) => (en ? (english[t] ?? t) : t))
    await page.locator('#find').click()
    const missed = await page.evaluate(
      ({ en, fields, names }) => {
        const input = document.querySelector('#q')
        const fail = []
        for (const query of [...fields, ...names]) {
          input.value = query
          input.dispatchEvent(new Event('input', { bubbles: true }))
          const hit = document.querySelector('#hit-0')
          const dest = hit && document.getElementById(decodeURIComponent(hit.hash.slice(1)))
          const fullTitle = query.replaceAll(' / ', en ? ' and ' : ' 与 ').replaceAll(' & ', ' and ')
          if (
            !dest ||
            dest.closest('article')?.id !== (en ? 'en-nodes' : 'nodes') ||
            (fields.includes(query)
              ? dest.dataset.field !== query
              : dest.tagName !== 'H3' || dest.textContent.trim() !== fullTitle)
          )
            fail.push(query)
        }
        return fail
      },
      { en, fields, names },
    )
    assert.deepEqual(missed, [])
    await page.keyboard.press('Escape')
    console.log('PASS', lang, names.length, 'nodes and', fields.length, 'native field lookups')
  }
  await page.keyboard.press('/')
  await page.locator('#q').fill('training.learning_rate')
  await page.keyboard.press('Enter')
  for (const lang of ['en', 'zh-CN', 'en']) {
    await page
      .locator('article[lang="' + lang + '"] tr.located[data-field="training.learning_rate"]')
      .waitFor()
    if (lang === 'en') await page.setViewportSize({ width: 360, height: 680 })
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false)
    await page.locator('#language').click()
  }
  await page.locator('html[lang="zh-CN"]').waitFor()
  assert.deepEqual(errors, [])
  console.log('PASS two-way anchors, field location and narrow offline view')
} finally {
  await chrome.close()
}
