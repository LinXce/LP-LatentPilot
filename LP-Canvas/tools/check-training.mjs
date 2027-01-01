// Opt-in hardware acceptance. Grants must be supplied by the local test launcher.
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { browser } from './chrome.mjs'
import { engine } from './with-engine.mjs'
import { waitUntil, http, submitNative } from './flows.mjs'
const opts = JSON.parse(await readFile(process.argv[2], 'utf8'))
const native = await readFile(opts.config, 'utf8')
await mkdir('local', { recursive: true })
let server = await engine(opts),
  chrome = await browser()
const errors = []
async function window() {
  const page = await chrome.newPage({ viewport: { width: 1536, height: 975 }, reducedMotion: 'reduce' })
  page.on('pageerror', (e) => {
    errors.push(e)
    console.error(e)
  })
  page.setDefaultTimeout(14000)
  await page.goto(server.url)
  await page.locator('.connection i.lit').waitFor()
  return page
}
let page = await window()
async function select(key) {
  await page.locator('.panel-toggle').click()
  await page.locator('[data-run="' + key + '"]').click()
  await page.locator('[data-current="' + key + '"]').waitFor()
  await page.getByRole('button', { name: '查看运行画布', exact: true }).click()
  await page.getByRole('button', { name: '回到草稿', exact: true }).waitFor()
  assert.equal(await page.locator('[id="in-training.max_steps"]').inputValue(), '20')
}
const untilActive = async (api, id, step) =>
  waitUntil(async () => {
    const row = await api('/runs/' + id)
    if (['failed', 'interrupted', 'stopped'].includes(row.status)) throw Error(row.status + ' ' + row.error)
    return row.progress?.step >= step && row
  }, 1200000)
try {
  const output = 'local/' + opts.tag
  let { api } = await http(server)
  let id = opts.existing
  if (!id) {
    await submitNative(page, native, false)
    const req = await waitUntil(async () => {
      const row = (await api('/runs')).runs[0]
      return row && row.name === opts.name && row
    })
    id = req.id
    await writeFile(resolve(output + '.id'), id)
    console.log('started', id)
    await untilActive(api, id, 1)
    await page.screenshot({ path: output + '-progress.png' })
    await chrome.close()
    console.log('browser closed, run continues')
    await untilActive(api, id, 3)
    const port = server.port
    await server.stop()
    server = await engine({ ...opts, port })
    api = (await http(server)).api
    assert.equal((await api('/runs/' + id)).id, id)
    chrome = await browser()
    page = await window()
    await select(id)
    console.log('reconnected after API restart', id)
    await untilActive(api, id, 10)
    await page.getByRole('button', { name: '样图', exact: true }).click()
    await page.locator('.thumbs img').first().waitFor({ timeout: 300000 })
    await page.screenshot({ path: output + '-live.png' })
    await page.getByRole('button', { name: '指标', exact: true }).click()
  } else {
    await select(id)
    if (opts.live) {
      console.log('reattached', id)
      await page.getByRole('button', { name: '样图', exact: true }).click()
      await page.locator('.thumbs img').first().waitFor({ timeout: 480000 })
      await page.screenshot({ path: output + '-live.png' })
      await page.getByRole('button', { name: '指标', exact: true }).click()
    }
  }
  const row = await waitUntil(async () => {
    const r = await api('/runs/' + id)
    return ['succeeded', 'failed', 'interrupted', 'stopped'].includes(r.status) && r
  }, 1200000)
  console.log(row.status, row.error, row.result?.metrics)
  assert.equal(row.status, 'succeeded')
  await page.locator('[data-status=succeeded]').waitFor()
  const { events } = await api('/runs/' + id + '/events?limit=1000')
  const steps = events.filter((e) => e.event === 'progress')
  const report = await api('/runs/' + id + '/artifacts')
  await writeFile(output + '.json', JSON.stringify({ row, events, report }, null, 2))
  assert.equal(report.integrity, 'verified')
  assert.equal(row.plan.steps_per_epoch, 4)
  assert.equal(steps.length, 20)
  assert.deepEqual(
    steps.map((e) => e.step),
    Array.from({ length: 20 }, (_, i) => i + 1),
  )
  assert.deepEqual(
    [4, 5, 10, 20].map((s) => steps[s - 1].epoch),
    [1, 2, 3, 5],
  )
  assert.deepEqual(
    report.samples.map((x) => x.step),
    [10, 20],
  )
  assert.deepEqual(
    report.checkpoints.map((x) => x.step),
    [10, 20],
  )
  assert.equal(events.filter((e) => e.event === 'sample').length, 2)
  assert.equal(events.filter((e) => e.event === 'training').length, 1)
  assert.equal(events.filter((e) => e.event === 'download').length, 0)
  await page.screenshot({ path: output + '-metrics.png' })
  await page.getByRole('button', { name: '产物', exact: true }).click()
  await page.locator('.artifact-item').first().waitFor()
  await page.screenshot({ path: output + '-artifacts.png' })
  await page.getByRole('button', { name: '样图', exact: true }).click()
  await page.waitForFunction(
    () =>
      document.querySelectorAll('.thumbs img').length === 2 &&
      [...document.querySelectorAll('.thumbs img')].every((img) => img.naturalWidth > 0),
  )
  await page.locator('.thumbs button').first().click()
  await page.getByLabel('右侧样图').selectOption({ index: 2 })
  await page.waitForFunction(
    () =>
      document.querySelectorAll('.comparison img').length === 2 &&
      [...document.querySelectorAll('.comparison img')].every((img) => img.naturalWidth > 0),
  )
  await page.waitForTimeout(300)
  await page.screenshot({ path: output + '-compare.png' })
  await page.getByRole('button', { name: '并排对比' }).click()
  await page.screenshot({ path: output + '-side.png' })
  assert.equal(errors.length, 0)
  console.log('PASS 1024 x 20 steps, schedule, 2 samples, checkpoints, gallery, queue', id)
} catch (e) {
  await page?.screenshot({ path: 'local/failure-training.png' }).catch(() => {})
  throw e
} finally {
  await chrome.close()
  await server.stop()
}
