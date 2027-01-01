import { withPage } from './with-engine.mjs'
import { fixture, http, waitUntil } from './flows.mjs'
import { readFile, readdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import assert from 'node:assert/strict'
const opts = await fixture()
console.log('home', opts.home)
await withPage(async (page, server, chrome) => {
  const { api, work } = await http(server)
  const second = await chrome.newPage({ viewport: { width: 1260, height: 900 } })
  await second.goto(server.url)
  await second.locator('.connection i.lit').waitFor()
  const request = await work(
    opts.native.replace('max_steps = 4', 'max_steps = 8000').replace('save_every = 2', 'save_every = 0'),
  )
  const other = await work(opts.native)
  const duplicate = await Promise.all(Array.from({ length: 5 }, () => api('/runs', request)))
  const id = duplicate[0].id
  const next = (await api('/runs', other)).id
  assert.ok(duplicate.every((r) => r.id === id) && id !== next)
  await page.locator('.panel-toggle').click()
  await page.locator('[data-run="' + id + '"]').click()
  await second.locator('.panel-toggle').click()
  await second.locator('[data-run="' + id + '"]').click()
  const get = (key) => api('/runs/' + key)
  await waitUntil(async () => (await get(id)).progress?.step >= 3)
  assert.equal((await get(next)).status, 'queued')
  const stop = async (p) => p.getByRole('button', { name: '正常停止', exact: true }).click()
  await stop(page)
  await page.getByRole('button', { name: '返回', exact: true }).click()
  const initial = (await get(id)).progress.step
  await waitUntil(async () => (await get(id)).progress.step > initial)
  await stop(second)
  await second.getByRole('button', { name: '确认停止训练' }).click()
  const stopped = await waitUntil(async () => {
    const r = await get(id)
    return ['failed', 'stopped'].includes(r.status) && r
  })
  assert.equal(stopped.status, 'stopped', stopped.error)
  assert.equal(stopped.result.integrity, 'verified')
  assert.ok(stopped.result.step >= initial && stopped.result.step < 8000)
  assert.equal(stopped.result.checkpoints.at(-1).step, stopped.result.step)
  await page.locator('[data-status=stopped]').waitFor({ timeout: 20000 })
  await page.getByRole('button', { name: '查看保存点', exact: true }).click()
  const recovery = page.locator('.recent-result.recovery')
  await recovery.waitFor()
  assert.ok((await recovery.innerText()).includes('第 ' + stopped.result.step + ' 步'))
  assert.ok(await recovery.getByRole('button', { name: '创建续训草稿' }).isEnabled())
  await api('/runs/' + id + '/control', { action: 'stop' })
  const completed = await waitUntil(async () => {
    const r = await get(next)
    return ['succeeded', 'failed'].includes(r.status) && r
  })
  assert.equal(completed.status, 'succeeded', completed.error)
  assert.equal(completed.progress.step, 4)
  assert.notEqual(completed.directory, stopped.directory)
  for (const [run, body] of [
    [stopped, request],
    [completed, other],
  ]) {
    const snap = await api('/runs/' + run.id + '/snapshot')
    assert.deepEqual(snap.flow, body.flow)
    assert.deepEqual(
      JSON.parse(await readFile(resolve(run.directory, 'workflow.lpflow.json'), 'utf8')),
      body.flow,
    )
    assert.equal(await readFile(resolve(run.directory, 'config.toml'), 'utf8'), snap.native)
    assert.deepEqual(run.result.documents.sort(), ['config.toml', 'workflow.lpflow.json'])
  }
  assert.equal((await readdir(resolve(opts.home, 'output'))).length, 2)
  const result = JSON.parse(await readFile(resolve(stopped.directory, 'result.json'), 'utf8'))
  assert.equal(result.step, stopped.result.step)
  console.log(
    'PASS two windows, same name, 5 retries, cancel stop, safe stop at',
    result.step,
    'next',
    completed.progress.step,
  )
  await second.close()
}, opts)
