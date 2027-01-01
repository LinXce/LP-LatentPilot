import assert from 'node:assert/strict'
import { readFile, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const { workflow_folder: folder } = JSON.parse(
  await readFile(new URL('../tests/contract-v1.json', import.meta.url), 'utf8'),
)

await withPage(async (page, server) => {
  const { api } = await http(server)
  const key = (name) => page.keyboard.press(name)
  const active = page.locator('.page-tab[aria-selected=true]')
  const tab = (name) => page.locator('.workflow-pages').getByRole('tab', { name, exact: true })
  const edit = page.getByLabel('重命名工作流')
  const popup = page.getByRole('menu', { name: /工作流操作/ })
  const item = (name) => popup.getByRole('menuitem', { name, exact: true })
  const menu = async (target) => {
    await target.click({ button: 'right' })
    await popup.waitFor()
  }
  const form = page.locator('dialog.entry-form')
  const field = form.getByLabel('名称', { exact: true })
  const finish = async (name) => {
    await field.fill(name)
    await form.getByRole('button', { name: '保存', exact: true }).click()
    await form.waitFor({ state: 'detached' })
  }
  const rows = async () => (await api('/library?kind=workflow')).items
  const read = (row) => api('/library/' + row.id)
  const steps = page.locator('[id="in-training.max_steps"]')
  const updates = (record) =>
    record.payload.nodes.find((n) => n.id === 'train').params['training.max_steps']
  const first = 'MOSS 角色训练',
    second = 'MOSS 风格训练',
    changed = 'MOSS 角色精调'
  const caps = await api('/capabilities')
  const capPath = '**/api/v1/capabilities'
  const folderRequests = []
  // Never launch a real Explorer window on the user's desktop during browser checks.
  await page.route('**/api/v1' + folder.path, (route) => {
    const request = route.request()
    folderRequests.push({ method: request.method(), body: request.postDataJSON() })
    return route.fulfill({ json: folder.response })
  })
  await page.route(capPath, (route) => route.fulfill({ json: { ...caps, workflow_folder: true } }))
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await menu(active)
  assert.ok(await item('打开本地文件夹').isDisabled())
  assert.match(await item('打开本地文件夹').getAttribute('title'), /先保存/)
  await key('Escape')
  await steps.fill('31')
  await key('Control+s')
  await finish(first)
  const original = (await rows())[0]
  const pathFor = (item) => join(server.home, 'workflows', item.info.file)
  const disk = async (item) => JSON.parse(await readFile(pathFor(item), 'utf8'))
  assert.deepEqual(await disk(original), (await read(original)).payload)
  const other = await api('/library/save', {
    kind: 'workflow',
    name: second,
    payload: (await read(original)).payload,
  })
  await key('Control+o')
  await page.locator('dialog.new-workflow .shelf-list').getByText(second, { exact: true }).dblclick()
  // The previous editor remains mounted but inert during the async local file read.
  await page.locator('dialog.new-workflow').waitFor({ state: 'detached' })
  await tab(second).waitFor()
  assert.equal(await active.innerText(), second)
  await steps.fill('77')
  await menu(tab(first))
  assert.equal(await active.innerText(), second)
  const target = await tab(first).boundingBox()
  assert.ok((await popup.boundingBox()).y >= target.y + target.height)
  assert.equal(await popup.getByRole('menuitem').count(), 4)
  assert.ok(await item('版本管理').isEnabled())
  assert.equal(await popup.locator('.keycap').count(), 4)
  await page.screenshot({ path: 'local/workflow-menu-light.png' })
  await page.screenshot({
    path: 'local/workflow-menu-preview.png',
    clip: { x: Math.floor(target.x) - 22, y: 0, width: 410, height: 197 },
  })
  await key('ArrowUp')
  assert.ok(await item('打开本地文件夹').evaluate((el) => el === document.activeElement))
  await key('Escape')
  await popup.waitFor({ state: 'detached' })
  assert.equal(await active.innerText(), second)
  assert.equal(await steps.inputValue(), '77')
  await menu(tab(first))
  await item('重命名').click()
  assert.equal(await edit.inputValue(), first)
  await edit.fill('放弃修改')
  await key('Escape')
  assert.equal(await active.innerText(), first)
  assert.ok(await active.evaluate((el) => el === document.activeElement))
  await active.press('Shift+F10')
  await popup.waitFor()
  await key('Enter')
  await edit.fill(changed)
  await key('Enter')
  await tab(changed).waitFor()
  assert.ok(await active.evaluate((el) => el === document.activeElement))
  assert.equal((await read(original)).name, first)
  await key('Control+z')
  await tab(first).waitFor()
  await key('Control+y')
  await tab(changed).waitFor()
  await key('Control+s')
  await active.locator('.dirty').waitFor({ state: 'detached' })
  assert.equal((await read(original)).name, changed)
  const renamed = await read(original)
  assert.equal((await disk(renamed)).name, changed)
  await assert.rejects(stat(pathFor(original)), { code: 'ENOENT' })
  assert.equal(updates(await read(original)), 31)
  assert.equal(await tab(second).locator('.dirty').count(), 1)
  console.log('PASS background tab menu, keyboard navigation, cancel, inline rename, undo, redo and save')

  await menu(tab(second))
  await key('Control+Shift+s')
  assert.equal(await field.inputValue(), second + ' 副本')
  await key('Escape')
  await form.waitFor({ state: 'detached' })
  assert.equal((await rows()).length, 2)
  await menu(tab(second))
  await item('另存为').click()
  await finish('风格副本')
  const copy = (await rows()).find((r) => r.name === '风格副本')
  assert.equal(updates(await read(copy)), 77)
  assert.equal(updates(await read(other)), 31)
  assert.notEqual((await read(copy)).payload.id, (await read(other)).payload.id)
  assert.equal(await active.innerText(), changed)
  assert.equal(await steps.inputValue(), '31')
  assert.equal(await tab('风格副本').count(), 1)
  console.log('PASS Save As on inactive tab uses its unsaved graph and preserves both original records')

  await menu(tab('风格副本'))
  const response = page.waitForResponse('**/api/v1' + folder.path)
  await item('打开本地文件夹').click()
  await popup.waitFor({ state: 'detached' })
  assert.equal((await response).status(), 200)
  assert.deepEqual(folderRequests, [{ method: 'POST', body: { ...folder.request, id: copy.id } }])
  assert.deepEqual(await disk(copy), (await read(copy)).payload)
  assert.notEqual(pathFor(copy), pathFor(other))
  assert.equal(await active.innerText(), changed)
  assert.equal((await rows()).length, 3)
  await page.setViewportSize({ width: 360, height: 680 })
  await page.evaluate(() => (document.documentElement.dataset.theme = 'dark'))
  await menu(tab('风格副本'))
  assert.ok(
    await popup.evaluate((el) => {
      const r = el.getBoundingClientRect()
      return (
        r.left >= 0 &&
        r.right <= innerWidth &&
        r.top >= 0 &&
        r.bottom <= innerHeight &&
        el.scrollWidth <= el.clientWidth
      )
    }),
  )
  await page.screenshot({ path: 'local/workflow-menu-dark-small.png' })
  await page.mouse.click(4, 450)
  await popup.waitFor({ state: 'detached' })
  await page.unroute(capPath)
  delete caps.workflow_folder
  await page.route(capPath, (route) => route.fulfill({ json: caps }))
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await menu(active)
  assert.ok(await item('打开本地文件夹').isDisabled())
  assert.ok(await item('另存为').isEnabled())
  await key('Escape')
  assert.equal(folderRequests.length, 1)
  console.log(
    'PASS selected file id, actual files, compact dark layout, outside dismissal and previous engine',
  )
})
