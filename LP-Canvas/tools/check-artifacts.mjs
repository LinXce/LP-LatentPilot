import { withPage } from './with-engine.mjs'
import { fixture, submitNative, http, waitUntil } from './flows.mjs'
import assert from 'node:assert/strict'
import { resolve, relative, isAbsolute } from 'node:path'
import { writeFile, readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'

const opts = await fixture()
opts.native +=
  '\n[sample]\nprompts = ["blue"]\nnegative_prompt = "red"\nwidth = 64\nheight = 64\nsteps = 6\nskip_layer = -1\nevery_steps = 2\nat_end = true\n'
console.log('artifacts', opts.home)
await withPage(async (page, server) => {
  const { api } = await http(server)
  await submitNative(page, opts.native)
  const id = await page.locator('.run-body').getAttribute('data-current')
  const end = await waitUntil(async () => {
    const r = await api('/runs/' + id)
    return ['failed', 'succeeded', 'interrupted'].includes(r.status) && r
  })
  assert.equal(end.status, 'succeeded', end.error)
  const listing = await api('/runs/' + id + '/artifacts')
  assert.equal(listing.samples.length, 2)
  assert.equal(listing.exports.length, 2)
  await page.getByRole('button', { name: '样图', exact: true }).click()
  await page.waitForFunction(
    () =>
      document.querySelectorAll('.thumbs img').length === 2 &&
      [...document.querySelectorAll('.thumbs img')].every((el) => el.naturalWidth === 64),
  )
  await page.locator('.thumbs button').first().click()
  await page.getByLabel('右侧样图').selectOption({ index: 2 })
  await page.locator('.comparison input[type=range]').waitFor({ state: 'attached' })
  await page.getByRole('button', { name: '并排对比' }).click()
  assert.equal(await page.locator('.comparison.side img').count(), 2)
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: '产物', exact: true }).click()
  const url = (k, a) => server.url + '/api/v1/runs/' + k + '/artifacts/' + a
  const request = page.context().request
  for (const part of [listing.exports[0], listing.samples[1]]) {
    const path = url(id, part.id)
    const before = await request.get(path)
    assert.ok(before.ok())
    assert.equal(
      createHash('sha256')
        .update(await before.body())
        .digest('hex'),
      part.sha256,
    )
    const duplicate = await request.get(url(crypto.randomUUID(), part.id))
    assert.equal(duplicate.status(), 404)
    const file = resolve(end.directory, part.path)
    const rel = relative(resolve(opts.home, 'output'), file)
    assert.ok(rel && !rel.startsWith('..') && !isAbsolute(rel))
    const content = await readFile(file)
    const invalid = Buffer.from(content)
    invalid[invalid.length - 1] ^= 1
    try {
      await writeFile(file, invalid)
      assert.ok(!(await request.get(path)).ok())
    } finally {
      await writeFile(file, content)
    }
  }
  const receipt = await request.get(url(id, listing.checkpoints[0].id))
  assert.equal(receipt.status(), 404)
  console.log('PASS verified PNGs, comparisons, exports, digest changes and run isolation', id)
}, opts)
