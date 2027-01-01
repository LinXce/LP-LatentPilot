import assert from 'node:assert/strict'
import { cp } from 'node:fs/promises'
import { resolve } from 'node:path'
import { captureSave } from './save-picker.mjs'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const name = '底模-39'
const dataset = '图片-39'
const source = await fixture()
const target = await fixture()
for (const [role, folder] of [
  ['--data', 'data'],
  ['--models', 'model'],
]) {
  const original = resolve(process.env.LP_FIXTURE, folder)
  const next = resolve(target.home, '机器二', folder)
  await cp(original, next, { recursive: true })
  target.args[target.args.indexOf(role) + 1] = next
}
async function register(server, bindData) {
  const { api } = await http(server)
  const { roots } = await api('/resources')
  const ref = (kind) => roots.find((r) => r.role === kind).ref
  const model = ref('models'),
    data = ref('data'),
    output = ref('output')
  await api('/library/save', {
    kind: 'model',
    name,
    payload: { 'components.base_model': 'moss_image_base', 'model.root': model },
  })
  async function add() {
    await api('/library/save', { kind: 'dataset', name: dataset, payload: { 'data.directory': data } })
  }
  if (bindData) await add()
  return { api, add, model, data, output }
}
async function file(page, machine = false) {
  const read = await captureSave(page)
  await page.locator('.flowname').click()
  await page.locator(machine ? '.local-workflow' : '.export-workflow').click()
  return read()
}
let portable, original
await withPage(async (page, server) => {
  const a = await register(server, true)
  await loadNative(page, source.native)
  portable = await file(page)
  assert.ok(portable.content.includes('@model/moss_image_base/' + name), portable.content.slice(0, 640))
  assert.ok(portable.content.includes('@dataset/' + dataset))
  assert.ok(portable.content.includes('@output/default'))
  for (const ref of [a.model, a.data, a.output, 'qa-run-']) assert.ok(!portable.content.includes(ref))
  original = await file(page, true)
  assert.ok(original.name.endsWith('.local.lpflow.json'))
  for (const ref of [a.model, a.data, a.output]) assert.ok(original.content.includes(ref))
}, source)

await withPage(async (page, server) => {
  const b = await register(server, false)
  const picker = page.locator('input[type=file]').first()
  await picker.setInputFiles({
    name: portable.name,
    mimeType: 'application/json',
    buffer: Buffer.from(portable.content),
  })
  await page.locator('[data-node=runtime]').waitFor()
  const partly = await file(page, true)
  assert.ok(partly.content.includes(b.model))
  assert.ok(partly.content.includes('@dataset/' + dataset))
  assert.ok(!original.content.includes(b.model))
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  const setup = page.locator('dialog.prepare')
  await click('训练准备')
  await setup.locator('.links-notice').waitFor()
  assert.match(await setup.innerText(), /1 项路径待绑定/)
  await setup.screenshot({ path: 'local/links-rebind.png' })
  await b.add()
  await click('重新匹配')
  await setup.locator('.links-notice').waitFor({ state: 'detached' })
  await click('开始预检')
  await page.locator('.check-tag.ready').waitFor({ timeout: 30000 })
  await click('返回画布')
  const rebound = await file(page, true)
  for (const ref of [b.model, b.data, b.output]) assert.ok(rebound.content.includes(ref))
  assert.ok(!original.content.includes(b.data))
  await page.keyboard.press('Control+z')
  assert.ok((await file(page, true)).content.includes('@dataset/' + dataset))
  assert.equal((await b.api('/runs')).total, 0)
  console.log('PASS two local services, share vs local, missing dataset, rebind, preflight and undo')
}, target)
