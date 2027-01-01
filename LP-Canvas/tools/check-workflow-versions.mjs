import assert from 'node:assert/strict'
import { http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

await withPage(async (page, server) => {
  const { api } = await http(server)
  const press = (name) => page.keyboard.press(name)
  const tab = (name) => page.locator('.workflow-pages').getByRole('tab', { name, exact: true })
  const steps = page.locator('[id="in-training.max_steps"]')
  const panel = page.locator('.workflow-versions')
  const button = (name) => panel.getByRole('button', { name, exact: true })
  const name = '小猫训练'
  const versions = async () => {
    await tab(name).click({ button: 'right' })
    await page.getByRole('menuitem', { name: '版本管理' }).click()
    await panel.waitFor()
  }
  const save = async (n) => {
    await panel.getByLabel('版本备注').fill('测试 ' + n)
    await button('保存版本').click()
    await panel.getByText('已记为 v' + n).waitFor()
    await button('从 v' + n + ' 新建分支').waitFor()
  }
  await steps.fill('31')
  await press('Control+s')
  const form = page.locator('dialog.entry-form')
  await form.getByLabel('名称', { exact: true }).fill(name)
  await form.getByRole('button', { name: '保存', exact: true }).click()
  await form.waitFor({ state: 'detached' })
  const row = (await api('/library?kind=workflow')).items[0]
  const current = async () =>
    (await api('/library/' + row.id)).payload.nodes.find((n) => n.id === 'train').params[
      'training.max_steps'
    ]
  await versions()
  await save(1)
  await button('从 v1 新建分支').click()
  await tab(name + ' · v1 分支').waitFor()
  await tab(name).click()
  await steps.fill('77')
  await tab(name + ' · v1 分支').click()
  // Operate on a dirty *inactive* page, not the visible branch.
  await versions()
  const diff = panel.locator('tbody tr').filter({ hasText: 'training.max_steps' })
  await diff.waitFor()
  assert.deepEqual(await diff.locator('td').allTextContents(), ['31', '77'])
  await save(2)
  assert.equal(await current(), 31)
  await panel.getByLabel('历史版本', { exact: true }).selectOption('1')
  await diff.waitFor()
  await panel.getByLabel('对比对象', { exact: true }).selectOption('2')
  await panel.getByRole('columnheader', { name: 'v2' }).waitFor()
  assert.deepEqual(await diff.locator('td').allTextContents(), ['31', '77'])
  await page.screenshot({ path: 'local/workflow-versions.png' })
  await button('回退到 v1').click()
  await button('确认替换草稿').click()
  await panel.waitFor({ state: 'detached' })
  assert.equal(await steps.inputValue(), '31')
  assert.ok(await tab(name).locator('.dirty').isVisible())
  await press('Control+z')
  assert.equal(await steps.inputValue(), '77')
  await press('Control+s')
  await tab(name).locator('.dirty').waitFor({ state: 'detached' })
  assert.equal(await current(), 77)
  assert.equal((await api('/library/' + row.id + '/workflow-versions')).items.length, 2)
  await page.route(/\/workflow-versions\?number=2$/, (route) => route.abort('failed'), { times: 1 })
  await versions()
  await button('刷新版本').click()
  await panel.getByText('参数、连接和节点布局相同。').waitFor()
  await button('从 v2 新建分支').waitFor()
  await panel.getByLabel('历史版本', { exact: true }).selectOption('1')
  await diff.waitFor()
  await button('回退到 v1').click()
  await button('确认替换草稿').click()
  await panel.waitFor({ state: 'detached' })
  assert.equal(await current(), 77)
  await press('Control+s')
  await tab(name).locator('.dirty').waitFor({ state: 'detached' })
  assert.equal(await current(), 31)
  console.log('Manual workflow versions, dirty inactive tab, branch, diff, undo, explicit restore')
})
