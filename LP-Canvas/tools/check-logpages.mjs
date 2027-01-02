import { withPage } from './with-engine.mjs'
import { fixture, http, submitNative, waitUntil } from './flows.mjs'
import assert from 'node:assert/strict'
const opts = await fixture()
const steps = 137
const native = opts.native
  .replace('max_steps = 4', 'max_steps = ' + steps)
  .replace('save_every = 2', 'save_every = 0')
assert.match(native, /device = "cpu"/)
await withPage(async (page, server) => {
  const { api } = await http(server)
  await submitNative(page, native)
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 200000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  assert.equal(row.progress.step, steps)
  const saved = await api('/runs/' + id + '/events?limit=1000')
  assert.equal(saved.events.length, row.seq)
  assert.ok(row.seq > 120)
  await page.getByRole('button', { name: '日志', exact: true }).click()
  const numbers = async () => (await page.locator('.log-line small').allTextContents()).map(Number)
  const earlier = page.getByRole('button', { name: '前 120 条' })
  const later = page.getByRole('button', { name: '后 120 条' })
  await waitUntil(async () => (await numbers()).length === 120)
  const first = await numbers()
  assert.ok(await later.isDisabled())
  assert.deepEqual(
    first,
    saved.events.slice(-120).map((e) => e.seq),
  )
  const copyLog = await page
    .locator('.log-line span')
    .last()
    .evaluate((line) => {
      const range = document.createRange()
      range.selectNodeContents(line)
      const selection = window.getSelection()
      selection.removeAllRanges()
      selection.addRange(range)
      const copied = window.dispatchEvent(
        new KeyboardEvent('keydown', { key: 'c', ctrlKey: true, bubbles: true, cancelable: true }),
      )
      selection.removeAllRanges()
      return copied
    })
  assert.ok(copyLog, 'log text must be copied by the browser, without canvas hotkeys')
  const pages = [...first]
  while (pages[0] > 1) {
    await earlier.click()
    await waitUntil(async () => (await numbers())[0] < pages[0])
    const entries = await numbers()
    assert.ok(entries.length <= 120)
    pages.unshift(...entries)
  }
  const heights = await page
    .locator('.log-line[data-event="stage"]')
    .evaluateAll((rows) => rows.map((el) => el.getBoundingClientRect().height))
  assert.ok(heights.length && heights.every((height) => height < 80), 'stage rows must size to their text')
  assert.equal(await page.locator('.log-line.stage').count(), 0)
  const ready = page.locator('.log-line[data-event="prepared"]')
  assert.ok((await ready.boundingBox()).height < 80)
  await ready.locator('summary').click()
  assert.match(await ready.locator('span').innerText(), /estimates/)
  await ready.locator('summary').click()
  assert.deepEqual(
    pages,
    Array.from({ length: row.seq }, (_, i) => i + 1),
  )
  assert.ok(await earlier.isDisabled())
  const forwards = await numbers()
  while (forwards.at(-1) < row.seq) {
    await later.click()
    await waitUntil(async () => (await numbers())[0] === forwards.at(-1) + 1)
    const entries = await numbers()
    assert.ok(entries.length > 0 && entries.length <= 120)
    forwards.push(...entries)
  }
  assert.deepEqual(forwards, pages)
  assert.ok(await later.isDisabled())
  assert.deepEqual(await numbers(), first)
  await earlier.click()
  await waitUntil(async () => (await numbers()).at(-1) === first[0] - 1)
  await page.getByRole('button', { name: '返回最新' }).click()
  await waitUntil(async () => (await numbers()).at(-1) === row.seq)
  assert.deepEqual(await numbers(), first)
  const scrolled = await page
    .locator('.log-lines')
    .evaluate((el) => el.scrollHeight - el.clientHeight - el.scrollTop)
  assert.ok(scrolled < 2, 'return to latest must scroll to the last event')
  await page.getByRole('button', { name: '指标', exact: true }).click()
  assert.match(await page.locator('.facts').innerText(), /137 \/ 137/)
  await api('/runs/' + id + '/events?limit=4000', undefined, 422)
  console.log(
    'PASS real tiny CPU training',
    steps,
    'updates,',
    pages.length,
    'events, 120-row pages in both directions and return to live metrics',
  )
}, opts)
