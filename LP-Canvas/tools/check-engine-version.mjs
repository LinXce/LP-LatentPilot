import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, http } from './flows.mjs'

const opts = await fixture()
opts.args.push('--output', resolve(opts.home, 'output'))
await withPage(async (page, server) => {
  const { api } = await http(server)
  const pausedOnly = process.env.LP_CHECK_PAUSED_ONLY === '1'
  if (pausedOnly) await api('/queue', { paused: true })
  const current = (await api('/capabilities')).engine_version
  const base = (await api('/resources')).roots.find((r) => r.role === 'imports').ref
  const source = '0.4.0.dev18'
  const name = '核对引擎默认值'
  const flow = { ...(await api('/workflows/import', { native: opts.native, base })), name, engine: source }
  const row = await api('/library/save', { kind: 'workflow', name, payload: flow })
  const read = () => api('/library/' + row.id)
  const before = await read()
  const key = (key) => page.keyboard.press(key)
  const dialog = page.locator('dialog.check')
  const button = (name, root = dialog) => root.getByRole('button', { name, exact: true })
  const warning = page.locator('.bar .compat-message')
  const dirty = page.locator('.page-tab[aria-selected=true] .dirty')
  const update = button('更新版本记录')
  const save = button('保存工作流')
  const review = dialog.locator('.engine-review')
  const ready = () => dialog.locator('.check-tag.ready').waitFor({ timeout: 90000 })
  const preflight = () => page.locator('.topbar .primary').click()
  async function open() {
    await key('Control+o')
    const picker = page.locator('dialog.new-workflow')
    await picker.locator('.shelf-list').getByText(name, { exact: true }).dblclick()
    await picker.waitFor({ state: 'detached' })
  }
  async function defaults() {
    assert.equal(await dialog.getByLabel('筛选生效参数').inputValue(), '引擎默认')
    const labels = await dialog.locator('.source-row button').allInnerTexts()
    assert.ok(labels.length > 0 && labels.every((s) => s === '引擎默认'))
  }
  async function close() {
    await button('返回画布').click()
    await dialog.waitFor({ state: 'detached' })
  }

  await open()
  await warning.click()
  await button('预检并核对默认值', page).click()
  await ready()
  await defaults()
  await button('查看全部参数').click()
  assert.equal(await dialog.getByLabel('筛选生效参数').inputValue(), '')
  await button('查看引擎默认值').click()
  await defaults()
  assert.ok((await review.innerText()).includes(source + ' · 本次预检 ' + current))
  assert.equal(await dirty.count(), 0)
  await update.click()
  await dirty.waitFor()
  assert.equal(await warning.count(), 0)
  assert.equal((await read()).payload.engine, source)
  assert.equal((await api('/runs')).total, 0)
  await close()
  await key('Control+z')
  await warning.waitFor()
  assert.equal(await dirty.count(), 0)
  await key('Control+y')
  await dirty.waitFor()
  assert.equal(await warning.count(), 0)
  await key('Control+z')
  await warning.waitFor()

  // Only a valid ready response for this check and training target can be accepted.
  const routePattern = '**/api/v1/checks/*'
  let change
  await page.route(routePattern, async (route) => {
    const response = await route.fetch()
    const item = await response.json()
    if (item.state === 'ready') Object.assign(item, change)
    await route.fulfill({ response, json: item })
  })
  for (change of [
    { state: 'failed', error: { message: '需要修正' } },
    { state: 'download' },
    { target: 'other' },
    { id: 'other' },
    { expires: 1 },
  ]) {
    await preflight()
    await dialog.locator('.check-tag:not(.checking)').waitFor({ timeout: 90000 })
    if (change.expires) {
      await button('重新预检').waitFor()
      assert.equal(await update.isDisabled(), true)
    } else assert.equal(await update.count(), 0)
    await close()
    assert.ok(await warning.isVisible())
    assert.equal(await dirty.count(), 0)
  }
  await page.unroute(routePattern)
  await preflight()
  await ready()
  await button('查看引擎默认值').click()
  await defaults()
  await button('原生 TOML').click()
  const toml = await dialog.locator('pre').innerText()
  await update.click()
  await save.click()
  await review.getByText('已保存到本地工作流。').waitFor()
  assert.equal(await dirty.count(), 0)
  let stored = await read()
  assert.equal(stored.revision, before.revision + 1)
  assert.equal(stored.payload.engine, current)
  for (const field of ['id', 'target', 'nodes', 'edges'])
    assert.deepEqual(stored.payload[field], before.payload[field], field)
  assert.equal(await dialog.locator('pre').innerText(), toml)
  await close()
  await key('Control+z')
  await warning.waitFor()
  assert.ok(await dirty.isVisible())

  // A save of the old version can complete after the user has redone the update.
  const path = '**/api/v1/library/save'
  let release
  const delayed = new Promise((resolve) => {
    release = resolve
  })
  await page.route(path, async (route) => {
    const response = await route.fetch()
    await delayed
    await route.fulfill({ response })
  })
  const sent = page.waitForRequest(path)
  await key('Control+s')
  await sent
  await key('Control+y')
  release()
  await page.locator('.workflow-pages .saving').waitFor({ state: 'detached' })
  await page.unroute(path)
  assert.equal((await read()).payload.engine, source)
  assert.equal(await warning.count(), 0)
  assert.ok(await dirty.isVisible())
  await key('Control+s')
  await dirty.waitFor({ state: 'detached' })
  stored = await read()
  assert.equal(stored.payload.engine, current)
  await button('关闭页签 ' + name, page).click()
  await open()
  assert.equal(await warning.count(), 0)
  await preflight()
  await ready()
  assert.equal(await review.count(), 0)
  await close()

  // An imported file with the same graph id is a distinct, initially unbound tab.
  await page
    .locator('input[type=file]')
    .first()
    .setInputFiles({
      name: 'old.lpflow.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(flow)),
    })
  await warning.waitFor()
  await preflight()
  await ready()
  await update.click()
  await save.click()
  const form = page.locator('dialog.entry-form')
  await form.getByLabel('名称', { exact: true }).fill('核对后的副本')
  await button('保存', form).click()
  await form.waitFor({ state: 'detached' })
  await review.getByText('已保存到本地工作流。').waitFor()
  assert.equal((await read()).revision, stored.revision)
  assert.equal((await api('/runs')).total, 0)
  await button('排队运行').click()
  await page
    .locator(pausedOnly ? '[data-status=queued]' : '[data-status=succeeded],[data-status=failed]')
    .waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const run = await api('/runs/' + id)
  assert.equal(run.status, pausedOnly ? 'queued' : 'succeeded', run.error)
  const snap = await api('/runs/' + id + '/snapshot')
  assert.equal(snap.flow.engine, current)
  assert.equal(snap.flow.name, '核对后的副本')
  assert.equal(snap.native.trim(), toml.trim())
  console.log(
    'PASS engine review, filtered defaults, invalid and expired checks, draft undo/redo, save, reopen, named import and unchanged ' +
      (pausedOnly ? 'queued snapshot' : 'CPU run'),
  )
}, opts)
