// Exercise the development proxy without mounting Canvas in the Python service.
import { browser } from './chrome.mjs'
import { localPort, engine } from './with-engine.mjs'
import { fixture, http, submitNative } from './flows.mjs'
import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { mkdir } from 'node:fs/promises'

await mkdir('local', { recursive: true })
const opts = await fixture()
const port = await localPort()
opts.args.push('--dev-port', String(port))
const service = await engine({ ...opts, apiOnly: true })
let chrome, site
try {
  const { api } = await http(service)
  assert.deepEqual(await (await fetch(service.url)).json(), {
    api: 1,
    service: 'LP-Trainer',
    canvas: false,
  })
  await api('/queue', { paused: true })
  process.env.LP_BACKEND = service.url
  site = await createServer({ server: { host: '127.0.0.1', port, strictPort: true }, logLevel: 'error' })
  await site.listen()
  chrome = await browser()
  const page = await chrome.newPage({ viewport: { width: 1440, height: 900 } })
  const errors = []
  page.on('pageerror', (e) => errors.push(e))
  page.setDefaultTimeout(18000)
  const origin = 'http://127.0.0.1:' + port
  await page.goto(origin)
  await page.locator('.connection i.lit').waitFor()
  const stream = page.waitForRequest((r) => r.url().includes('/stream?'))
  await submitNative(page, opts.native)
  const body = page.locator('.run-body')
  await page.locator('[data-status=queued]').waitFor()
  const id = await body.getAttribute('data-current')
  assert.ok((await stream).url().startsWith(origin + '/api/v1/runs/' + id + '/stream?'))
  assert.equal((await api('/runs/' + id)).status, 'queued')
  await page.getByRole('button', { name: '取消排队', exact: true }).click()
  await page.getByRole('button', { name: '确认取消排队', exact: true }).click()
  await page.locator('[data-status=canceled]').waitFor()
  assert.equal((await api('/runs/' + id)).status, 'canceled')
  assert.deepEqual(errors, [])
  console.log(
    'PASS independent Vite proxy, engine without static folder, authenticated preview, submission, SSE and cancellation',
  )
} finally {
  await chrome?.close()
  await site?.close()
  await service.stop()
}
