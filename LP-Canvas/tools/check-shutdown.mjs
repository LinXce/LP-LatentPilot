import assert from 'node:assert/strict'
import contract from '../tests/contract-v1.json' with { type: 'json' }
import { engine, withPage } from './with-engine.mjs'
import { fixture, http, waitUntil } from './flows.mjs'
const settingsAlert = (page) => page.getByRole('region', { name: '设置', exact: true }).getByRole('alert')
const opts = await fixture()
console.log('shutdown', opts.home)
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  await api('/queue', { paused: true })
  const first = await api(
    '/runs',
    await work(
      opts.native.replace('max_steps = 4', 'max_steps = 6000').replace('save_every = 2', 'save_every = 0'),
    ),
  )
  const inspect = async () => {
    await page.locator('.connection').click()
    await page.getByRole('tab', { name: '资源与服务', selected: true }).waitFor()
    assert.equal(await page.locator('dialog[open]').count(), 0)
    await page.getByRole('button', { name: '退出服务', exact: true }).click()
    await page.getByRole('button', { name: '正常停止并退出服务', exact: true }).waitFor()
  }
  await inspect()
  await page.getByRole('button', { name: '取消', exact: true }).click()
  await inspect()
  await api('/queue', { paused: false })
  await waitUntil(async () => (await api('/runs/' + first.id)).progress?.step > 2)
  await page.getByRole('button', { name: '正常停止并退出服务', exact: true }).click()
  await settingsAlert(page).filter({ hasText: '排队状态已变化' }).waitFor()
  assert.equal((await api('/runs/' + first.id)).status, 'running')
  await page.keyboard.press('Escape')
  console.log('PASS claiming a reviewed queued task invalidates shutdown without stopping training')
  await inspect()
  const second = await api('/runs', await work(opts.native))
  await page.getByRole('button', { name: '正常停止并退出服务', exact: true }).click()
  await settingsAlert(page).filter({ hasText: '已变化' }).waitFor()
  await page.getByRole('button', { name: '退出服务', exact: true }).click()
  const confirmed = page.waitForRequest('**/api/v1/service/shutdown')
  await page.getByRole('button', { name: '正常停止并退出服务', exact: true }).click()
  assert.deepEqual((await confirmed).postDataJSON(), { ...contract.shutdown, ids: [second.id, first.id] })
  await waitUntil(async () => server.cmd.exitCode === 0, 60000)
  const after = await engine({ ...opts, port: server.port })
  try {
    const b = await http(after)
    const r = await b.api('/runs/' + first.id)
    const queued = await b.api('/runs/' + second.id)
    assert.equal(r.status, 'stopped', r.error)
    assert.ok(r.result.checkpoints.length)
    assert.equal(r.result.step, r.result.checkpoints.at(-1).step)
    assert.equal(queued.status, 'queued')
    assert.equal((await b.api('/runs')).paused, true)
    await b.api('/runs/' + queued.id + '/control', { action: 'cancel' })
    console.log(
      'PASS cancel shutdown, guard changed jobs, drain service, verified step',
      r.result.step,
      'paused after restart',
    )
  } finally {
    await after.stop()
  }
}, opts)

await withPage(async (page, first) => {
  const button = (name) => page.getByRole('button', { name, exact: true })
  await page.locator('.connection').click()
  await button('退出服务').click()
  await button('确认退出服务').waitFor()
  await first.stop()
  const next = await engine({ port: first.port })
  try {
    // An ordinary poll re-authenticates with a different empty service on the same port.
    const connected = page.waitForResponse((r) => r.url().includes('/monitor?') && r.ok())
    await page.evaluate(() => {
      window.dispatchEvent(new Event('pagehide'))
      window.dispatchEvent(new Event('pageshow'))
    })
    await connected
    const request = page.waitForResponse('**/api/v1/service/shutdown')
    await button('确认退出服务').click()
    assert.equal((await request).status(), 403)
    await settingsAlert(page).filter({ hasText: '重新连接' }).waitFor()
    assert.equal((await (await http(next)).api('/capabilities')).closing, false)
    console.log('PASS an open confirmation cannot stop a replacement service after a background reconnect')
  } finally {
    await next.stop()
  }
})
