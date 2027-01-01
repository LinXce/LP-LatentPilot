import assert from 'node:assert/strict'
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { http, waitUntil } from './flows.mjs'
import { withPage } from './with-engine.mjs'

await withPage(async (page, server) => {
  const { api } = await http(server)
  const home = server.home
  const steps = page.locator('[id="in-training.max_steps"]')
  const name = '训练 & 文件, 01'
  const dialog = page.locator('dialog.new-workflow')
  const form = page.locator('dialog.entry-form')
  const key = (k) => page.keyboard.press(k)
  const button = (title, root = page) => root.getByRole('button', { name: title, exact: true })
  const rows = async () => (await api('/library?kind=workflow')).items
  const save = async (title) => {
    await form.getByLabel('名称', { exact: true }).fill(title)
    await button('保存', form).click()
    await form.waitFor({ state: 'detached' })
  }
  const train = (w) => w.nodes.find((n) => n.kind === 'train').params
  const onDisk = async (path) => JSON.parse(await readFile(path, 'utf8'))
  await steps.fill('53')
  await key('Control+s')
  await save(name)
  const [original] = await rows()
  const path = join(home, 'workflows', original.info.file)
  const before = await onDisk(path)
  assert.equal(train(before)['training.max_steps'], 53)
  const nextDraft = page.waitForResponse(
    (r) =>
      r.url().endsWith('/workflow-drafts') &&
      r.request().method() === 'POST' &&
      r.request().postDataJSON().flow.name === name,
  )
  await steps.fill('77')
  await steps.press('Tab')
  const draft = await nextDraft
  assert.ok(draft.ok())
  const slot = draft.request().postDataJSON().key
  const recovery = join(home, 'drafts', 'page-' + slot + '.lpflow.json')
  assert.equal(train(await onDisk(recovery))['training.max_steps'], 77)
  assert.deepEqual(await onDisk(path), before)
  assert.equal((await rows()).length, 1)
  console.log('PASS automatic draft JSON isolated from the saved workflow')

  const external = structuredClone(before)
  train(external)['training.max_steps'] = 92
  await writeFile(path, JSON.stringify(external))
  const conflict = page.waitForResponse('**/api/v1/library/save')
  await key('Control+s')
  assert.equal((await conflict).status(), 409)
  await form.getByText(/原条目未被覆盖/).waitFor()
  await save('保留本机修改')
  assert.deepEqual(await onDisk(path), external)
  const copy = (await rows()).find((r) => r.name === '保留本机修改')
  assert.equal(train(await onDisk(join(home, 'workflows', copy.info.file)))['training.max_steps'], 77)
  assert.equal(await steps.inputValue(), '77')
  console.log('PASS stale save prompts for a copy and retains both revisions')

  await key('Control+o')
  await dialog.locator('.shelf-list').getByText(name, { exact: true }).waitFor()
  const moved = join(home, 'workflows', '自定义 & 分组', '文件夹中的新名称.lpflow.json')
  await mkdir(join(home, 'workflows', '自定义 & 分组'))
  await rename(path, moved)
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  const target = dialog.locator('.shelf-list').getByText('文件夹中的新名称', { exact: true })
  await target.click()
  await dialog.locator('.file-name').getByText('自定义 & 分组/文件夹中的新名称.lpflow.json').waitFor()
  await target.dblclick()
  await dialog.waitFor({ state: 'detached' })
  const reopened = await api('/library/' + original.id)
  assert.equal(reopened.info.file, '自定义 & 分组/文件夹中的新名称.lpflow.json')
  assert.equal(await steps.inputValue(), '92')
  await steps.fill('93')
  const result = page.waitForResponse('**/api/v1/library/save')
  await key('Control+s')
  assert.ok((await result).ok())
  assert.equal(train(await onDisk(moved))['training.max_steps'], 93)
  const backup = join(home, 'backups', 'workflows', original.id + '.lpflow.json')
  assert.deepEqual(await onDisk(backup), external)
  console.log('PASS folder search, external rename, move, save in place and exact previous-version backup')

  // A clean tab follows an Agent edit on restart, even when the graph id
  // matches a second saved workflow. A dirty tab remains the user's draft.
  const savedGraph = await onDisk(moved)
  train(savedGraph)['training.max_steps'] = 104
  await writeFile(moved, JSON.stringify(savedGraph))
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await page.waitForFunction(() => document.getElementById('in-training.max_steps')?.value === '104')
  await steps.fill('111')
  await steps.press('Tab')
  await page.waitForFunction(() => localStorage.getItem('lp.canvas.workflow.v1')?.includes('111'))
  train(savedGraph)['training.max_steps'] = 93
  await writeFile(moved, JSON.stringify(savedGraph))
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  assert.equal(await steps.inputValue(), '111')
  assert.equal(train(await onDisk(moved))['training.max_steps'], 93)
  console.log('PASS clean tabs load a newer disk revision, dirty tabs retain their local draft')

  // Simulate losing only the isolated test browser's storage. Do not import or bind the recovery copy.
  await steps.fill('129')
  await steps.press('Tab')
  const stored = await waitUntil(async () => {
    const entries = (await api('/workflow-drafts')).items
    for (const e of entries) {
      const flow = await api('/workflow-drafts/' + e.key)
      if (train(flow)['training.max_steps'] === 129) return e
    }
  }, 7500)
  await page.evaluate(() => localStorage.clear())
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await key('Control+o')
  await button('最近草稿', dialog).click()
  const entry = dialog.locator('.draft-list').getByText(stored.name, { exact: true }).first()
  await entry.dblclick()
  await dialog.waitFor({ state: 'detached' })
  assert.equal(await steps.inputValue(), '129')
  await key('Control+s')
  await form.waitFor()
  await key('Escape')
  assert.equal(train(await onDisk(moved))['training.max_steps'], 93)
  assert.equal((await rows()).length, 2)
  console.log('PASS recovery from file after clearing browser cache, no binding or implicit overwrite')

  // On a medium-height desktop the loading preview used to shrink the dialog by
  // 48px between pointer events. The second click then opened the preceding row.
  await form.waitFor({ state: 'detached' })
  await page.setViewportSize({ width: 1300, height: 860 })
  await key('Control+o')
  await dialog.locator('.file-name').waitFor()
  const second = dialog.locator('.shelf-list strong').nth(1)
  const secondTitle = await second.innerText()
  await second.dblclick()
  await dialog.waitFor({ state: 'detached' })
  assert.equal(await page.locator('.page-tab[aria-selected=true]').getAttribute('aria-label'), secondTitle)
  console.log('PASS double-click keeps the same row under the pointer during preview loading')

  // Switch to a tab that is already open before the 360 ms draft timer fires.
  const flushed = page.waitForResponse((response) => {
    if (!response.url().endsWith('/workflow-drafts') || response.request().method() !== 'POST') return false
    const { flow } = response.request().postDataJSON()
    return flow.name === secondTitle && train(flow)['training.max_steps'] === 137
  })
  await steps.fill('137')
  await steps.press('Tab')
  await page
    .locator('.page-tab[aria-selected=false]')
    .first()
    .evaluate((tab) => tab.click())
  const response = await flushed
  assert.ok(response.ok())
  const latest = await api('/workflow-drafts/' + response.request().postDataJSON().key)
  assert.equal(train(latest)['training.max_steps'], 137)
  console.log('PASS a fast tab switch flushes the outgoing draft to its own recovery file')
})
