import assert from 'node:assert/strict'
import { engine, withPage } from './with-engine.mjs'
import { fixture, http, waitUntil } from './flows.mjs'
const opts = await fixture()
console.log('shutdown', opts.home)
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const first = await api(
    '/runs',
    await work(
      opts.native.replace('max_steps = 4', 'max_steps = 6000').replace('save_every = 2', 'save_every = 0'),
    ),
  )
  const inspect = async () => {
    await page.locator('.connection').click()
    await page.getByRole('button', { name: '退出服务', exact: true }).click()
    await page.getByRole('button', { name: '正常停止并退出服务', exact: true }).waitFor()
  }
  await inspect()
  await page.getByRole('button', { name: '取消', exact: true }).click()
  await waitUntil(async () => (await api('/runs/' + first.id)).progress?.step > 2)
  await inspect()
  const second = await api('/runs', await work(opts.native))
  await page.getByRole('button', { name: '正常停止并退出服务', exact: true }).click()
  await page.locator('.modal .error').filter({ hasText: '已变化' }).waitFor()
  await page.getByRole('button', { name: '退出服务', exact: true }).click()
  await page.getByRole('button', { name: '正常停止并退出服务', exact: true }).click()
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
