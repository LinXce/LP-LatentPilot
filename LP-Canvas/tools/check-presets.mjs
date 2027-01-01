import { withPage } from './with-engine.mjs'
import { fixture, http, loadNative } from './flows.mjs'
import assert from 'node:assert/strict'
const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const shot = (name) => page.screenshot({ path: 'local/presets-' + name + '.png' })
  const exact = (name, root = page) => root.getByRole('button', { name, exact: true })
  const menu = (name) => page.getByRole('menuitem', { name, exact: true }).click()
  const card = (k) => page.locator('[data-node="' + k + '"] header strong').first()
  const right = async (k) => {
    await card(k).click({ button: 'right' })
    await page.locator('.node-context').waitFor()
  }
  const namefield = page.locator('.preset-name input')
  await loadNative(page, opts.native)

  const preflight = async () => {
    await exact('预检').click()
    await exact('排队运行').waitFor({ timeout: 120000 })
    await exact('原生 TOML').click()
    const toml = await page.locator('.check pre').innerText()
    await page.keyboard.press('Escape')
    await page.locator('.check').waitFor({ state: 'hidden' })
    return toml
  }
  const old = await preflight()
  const bucket = page.locator('.bundle')
  const checkEndpoint = async () => {
    const error = await page.evaluate(() => {
      const button = document.querySelector('.bundle [data-pin=adapted]').getBoundingClientRect()
      const screen = [...document.querySelectorAll('.wires path.hit')].map((path) => {
        const p = path.getPointAtLength(0).matrixTransform(path.getScreenCTM())
        return Math.hypot(p.x - button.x - button.width / 2, p.y - button.y - button.height / 2)
      })
      return Math.min(...screen)
    })
    assert.ok(error < 1.1, '端点偏差 ' + error)
  }
  let downloads = 0
  page.on('download', () => downloads++)
  const wrap = async () => {
    await card('model').click()
    await card('adapter').click({ modifiers: ['Control'] })
    await right('adapter')
    const left = await page.locator('.node-context').evaluate((el) => {
      const box = el.getBoundingClientRect()
      return [...el.querySelectorAll('button svg')].map(
        (icon) => icon.getBoundingClientRect().left - box.left,
      )
    })
    assert.equal(left.length, 2)
    assert.ok(left[0] < 24 && left[0] === left[1], 'Context menu icons must share the left column')
    await menu('封装为子工作流')
    await namefield.fill('MOSS 训练模型')
    await shot('wrap')
    await exact('封装节点').click()
    await page.locator('.bundle').waitFor()
    await shot('wrapped')
  }
  const savePage = async (name) => {
    await page.keyboard.press('Control+s')
    const form = page.locator('dialog.entry-form')
    await form.getByLabel('名称', { exact: true }).fill(name)
    const resp = page.waitForResponse('**/api/v1/library/save')
    await exact('保存', form).click()
    const json = await (await resp).json()
    await form.waitFor({ state: 'detached' })
    return (await api('/library/' + json.id)).payload
  }
  const save = async (title) => {
    await menu('保存为预设')
    await namefield.fill(title)
    await exact('保存预设').click()
    await page.locator('.edit-preset').waitFor({ state: 'hidden' })
  }
  await right('train')
  await save('步数和批次')
  await wrap()
  await page.locator('.bundle header strong').click({ button: 'right' })
  await save('训练模型')
  await exact('我的预设').click()
  await page.locator('.preset-detail h5').first().waitFor()
  await shot('library')
  await page.keyboard.press('Escape')

  const a = await bucket.boundingBox(),
    d = await page.locator('[data-node=set0]').boundingBox()
  assert.ok(a.y + a.height < d.y)
  assert.equal(await page.locator('[data-node=model]').count(), 0)
  await checkEndpoint()
  assert.equal(await preflight(), old)
  const box = await bucket.locator('header strong').boundingBox()
  const x = box.x + 12,
    y = box.y + 4
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + 67, y - 60, { steps: 6 })
  await checkEndpoint()
  await page.mouse.up()
  await checkEndpoint()
  assert.ok(Math.abs((await bucket.boundingBox()).x - a.x - 67) < 2)
  const field = bucket.locator('[data-param="lora.rank"] input')
  await field.fill('6')
  await field.blur()
  assert.equal(await page.locator('.bundle-inspector input[id$="lora.rank"]').inputValue(), '6')
  await page.keyboard.press('Control+z')
  assert.equal(await field.inputValue(), '4')
  await exact('展开子工作流').click()
  await card('model').waitFor()
  await exact('收起子工作流').click()
  await checkEndpoint()
  const saved = await savePage('组装后')
  assert.equal(saved.nodes.length, 7)
  assert.equal(saved.nodes.filter((n) => n.bundle?.compact).length, 2)
  const goal = page.locator('[id="in-training.max_steps"]')
  await page.getByRole('tab', { name: 'MOSS 单任务', exact: true }).click()
  await card('train').click()
  await goal.fill('13')
  await goal.blur()
  await right('train')
  await menu('应用预设')
  await page.locator('.preset-detail h5').waitFor()
  assert.equal(await page.locator('.preset-items button').count(), 1)
  await exact('应用到此节点').click()
  assert.equal(await goal.inputValue(), '4')
  await page.keyboard.press('Control+z')
  assert.equal(await goal.inputValue(), '13')
  await exact('我的预设').click()
  await page.getByLabel('搜索预设').fill('训练模型')
  await page.locator('.preset-items button').filter({ hasText: '训练模型' }).click()
  await exact('添加到画布').click()
  await bucket.waitFor()
  await shot('insert')
  const duplicate = await savePage('跨页副本')
  const newNodes = duplicate.nodes.filter((n) => n.bundle)
  assert.equal(newNodes.length, 2)
  assert.ok(newNodes.every((n) => !saved.nodes.some((o) => o.id === n.id || n.group === o.group)))
  const target = newNodes.find((n) => n.kind === 'adapter').id,
    source = newNodes.find((n) => n.kind === 'model').id
  assert.ok(duplicate.edges.some((e) => e.source === source && e.target === target))
  assert.ok(!newNodes.find((n) => n.kind === 'model').params['model.root'])
  assert.equal(duplicate.target, 'train')
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await bucket.waitFor()
  await exact('我的预设').click()
  await page.locator('.preset-items button').filter({ hasText: '训练模型' }).click()
  await exact('删除预设').click()
  await exact('确认删除预设').click()
  await page.locator('.preset-items button').filter({ hasText: '训练模型' }).waitFor({ state: 'detached' })
  await page.keyboard.press('Escape')
  assert.equal((await api('/library?kind=preset')).total, 1)
  await bucket.waitFor()
  await page.getByRole('tab', { name: '组装后', exact: true }).click()
  await exact('预检').click()
  await exact('排队运行').click({ timeout: 120000 })
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const run = await api('/runs/' + id)
  assert.equal(run.status, 'succeeded', run.error)
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.native.trim(), old.trim())
  assert.equal(snapshot.flow.nodes.filter((n) => n.bundle?.compact).length, 2)
  await exact('查看运行画布').click()
  await exact('回到草稿').waitFor()
  await card('model').waitFor()
  assert.equal(await bucket.count(), 0)
  await exact('回到草稿').click()
  await bucket.waitFor()
  console.log(
    'PASS same native parameters at submission, real CPU training and read-only snapshot expansion',
  )
  assert.equal(downloads, 0)
  console.log(
    'PASS presets, external wires, drag, inline editing, same preflight, cross-tab apply, undo, insert and reload',
  )
}, opts)
