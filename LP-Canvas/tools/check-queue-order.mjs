import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
import { http } from './flows.mjs'

await withPage(async (page, service) => {
  const { api } = await http(service)
  const control = page.locator('.run-panel button[title*="出队"]')
  const list = '**/api/v1/runs?limit=25*'
  const initial = page.waitForResponse(list)
  await page.locator('.panel-toggle').click()
  await (await initial).finished()
  await control.waitFor()
  const writes = []
  page.on('request', (r) => {
    if (r.method() === 'POST' && r.url().endsWith('/queue')) writes.push(r.postDataJSON().paused)
  })
  // Return a stale list after the newer control response and readback.
  for (const paused of [true, false]) {
    const old = Promise.withResolvers()
    const release = Promise.withResolvers()
    const done = Promise.withResolvers()
    await page.route(
      list,
      async (r) => {
        const response = await r.fetch()
        old.resolve((await response.json()).paused)
        await release.promise
        await r.fulfill({ response })
        done.resolve()
      },
      { times: 1 },
    )
    try {
      await page.getByTitle('刷新任务', { exact: true }).click()
      assert.equal(await old.promise, !paused)
      const fresh = page.waitForResponse(list, { timeout: 2500 })
      await control.click()
      assert.equal((await (await fresh).json()).paused, paused)
    } finally {
      release.resolve()
    }
    await done.promise
    await page.evaluate(
      () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
    )
    assert.equal((await api('/runs')).paused, paused)
    assert.equal(await control.innerText(), paused ? '继续' : '暂停')
  }
  await page.route(
    '**/api/v1/queue',
    (r) => r.fulfill({ status: 409, json: { error: { message: '状态已变化' } } }),
    { times: 1 },
  )
  const retry = page.waitForResponse(list, { timeout: 2500 })
  await control.click()
  assert.equal((await (await retry).json()).paused, false)
  assert.equal(await control.innerText(), '暂停')
  assert.deepEqual(writes, [true, false, true])
  assert.equal((await api('/runs')).total, 0)
  console.log('PASS pause and resume outrun stale polls, failed control reads the empty queue back')
})
