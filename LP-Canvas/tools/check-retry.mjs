import assert from 'node:assert/strict'
import { fixture, http, loadNative, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  await api('/queue', { paused: true })
  const run = page.getByRole('button', { name: '预检并运行', exact: true })
  const retry = page.locator('.bar button.retry')
  const batch = page.locator('.inspector [id="in-training.batch_size"]')
  const reload = async () => {
    await page.reload()
    await page.locator('.connection i.lit').waitFor()
    await page.locator('.stage').waitFor()
  }
  const submissions = []
  let accepted
  await page.route('**/api/v1/runs', async (route) => {
    if (route.request().method() !== 'POST') return route.continue()
    submissions.push(route.request().postDataJSON())
    if (submissions.length === 1) {
      // The server committed the request but its response never reached the UI.
      accepted = await (await route.fetch()).json()
      return route.abort('connectionreset')
    }
    if (submissions.length === 2 || submissions.length === 10) return route.continue()
    if (submissions.length === 4) return route.fulfill({ json: { status: 'queued' } })
    if (submissions.length === 5 || submissions.length === 6)
      return route.fulfill({ status: 403, json: { error: { message: '会话已过期' } } })
    if (submissions.length === 7)
      return route.fulfill({ status: 429, json: { error: { message: '稍后重试' } } })
    if (submissions.length === 8) return route.fulfill({ json: { ...accepted, workflow: 'other' } })
    if (submissions.length === 9) return route.fulfill({ json: { ...accepted, request_id: 'other' } })
    return route.fulfill({ status: 422, json: { error: { message: '测试拦截' } } })
  })
  await loadNative(page, opts.native)
  await batch.fill('2')
  await run.click()
  await retry.waitFor()
  assert.equal(accepted.status, 'queued')
  await page.keyboard.press('Escape')
  await batch.fill('4')
  await batch.press('Tab')
  await reload()
  assert.equal(await batch.inputValue(), '4')
  assert.ok(await run.isDisabled())
  assert.equal(submissions.length, 1)
  const reply = page.waitForResponse((r) => r.url().endsWith('/runs') && r.request().method() === 'POST')
  await retry.click()
  assert.equal((await (await reply).json()).id, accepted.id)
  await retry.waitFor({ state: 'detached' })
  assert.deepEqual(submissions, [submissions[0], submissions[0]])
  assert.equal((await api('/runs')).total, 1)
  assert.equal((await api('/runs/' + accepted.id + '/snapshot')).config.training.batch_size, 2)
  assert.equal(await batch.inputValue(), '4')
  assert.equal(await page.evaluate(() => sessionStorage.getItem('lp.canvas.pending')), null)
  // The retry control hides while followSubmission is still fetching the queue.
  // Pending storage can clear before those requests release the busy flag.
  await run.and(page.locator(':enabled')).waitFor({ timeout: 5000 })
  assert.ok(await run.isEnabled())
  console.log('PASS manual retry after lost response reuses one queued job and preserves the newer draft')

  const body = submissions[0]
  const inject = (raw) => page.evaluate((s) => sessionStorage.setItem('lp.canvas.pending', s), raw)
  for (const raw of [
    '{',
    'null',
    '{}',
    '{"flow":null}',
    JSON.stringify({ flow: body.flow, request_id: body.request_id }),
    JSON.stringify({ ...body, request_id: 'short' }),
    JSON.stringify({ ...body, check_id: [] }),
    JSON.stringify({ ...body, target: 'missing' }),
    JSON.stringify({ ...body, flow: { ...body.flow, nodes: [] } }),
    JSON.stringify({ ...body, allow_download: 'false' }),
  ]) {
    await inject(raw)
    await reload()
    await page.getByText(/无法恢复上次提交记录/).waitFor()
    assert.equal(await retry.count(), 0)
    assert.equal(await page.evaluate(() => sessionStorage.getItem('lp.canvas.pending')), null)
    assert.ok(await run.isEnabled())
    assert.equal(await batch.inputValue(), '4')
  }
  assert.equal(submissions.length, 2)
  console.log(
    'PASS invalid and incomplete retry data leave the canvas usable and drafts intact, no resubmission',
  )
  // Older services received save policy links in reverse. A retry must
  // preserve that representation, even when the editor reads both forms.
  const legacy = structuredClone(body)
  const edge = legacy.flow.edges.find((e) => e.port === 'output')
  assert.equal(edge.source, legacy.target)
  const source = edge.source
  edge.source = edge.target
  edge.target = source
  await inject(JSON.stringify(legacy))
  await reload()
  await retry.waitFor()
  assert.equal(submissions.length, 2)
  await retry.click()
  await page.getByText('测试拦截', { exact: true }).waitFor()
  assert.deepEqual(submissions[2], legacy)
  assert.equal(submissions.length, 3)
  assert.equal((await api('/runs')).total, 1)
  console.log('PASS legacy execution links and request id are unchanged on retry')

  // An HTTP 200 without the task id cannot safely complete an unknown submission.
  await inject(JSON.stringify(body))
  await reload()
  await retry.click()
  await page.getByText(/提交结果未知。可用原编号重试/).waitFor()
  assert.deepEqual(await page.evaluate(() => JSON.parse(sessionStorage.getItem('lp.canvas.pending'))), body)
  assert.ok(await run.isDisabled())
  // The 403 retries the session once. A foreign receipt or temporary failure
  // still leaves the original request available for explicit confirmation.
  for (const count of [6, 7, 8, 9]) {
    await retry.click()
    await waitUntil(() => submissions.length === count, 5000)
    await retry.and(page.locator(':enabled')).waitFor()
    assert.deepEqual(
      await page.evaluate(() => JSON.parse(sessionStorage.getItem('lp.canvas.pending'))),
      body,
    )
    assert.ok(await run.isDisabled())
  }
  await retry.click()
  await retry.waitFor({ state: 'detached' })
  await page.waitForFunction(() => !sessionStorage.getItem('lp.canvas.pending'))
  assert.deepEqual(submissions.slice(3), Array(7).fill(body))
  assert.equal((await api('/runs')).total, 1)
  assert.equal(await batch.inputValue(), '4')
  console.log(
    'PASS lost, incomplete and unrelated receipts, expired session and throttling keep the original request',
  )
}, opts)
