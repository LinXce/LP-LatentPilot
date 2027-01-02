import assert from 'node:assert/strict'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, http, loadNative } from './flows.mjs'

const opts = await fixture()
const samples = resolve(opts.home, 'mixed-001')
await mkdir(samples)
opts.args.push('--data', samples)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const captions = [
    ['a.txt', '1girl, short_hair, blue_eyes'],
    ['b.txt', 'A short sentence, with a comma.'],
    [
      'c.txt',
      JSON.stringify({ caption: { long: 'blue square', medium: 'blue', short: 'blue' }, borders: [] }),
    ],
    ['d.json', JSON.stringify({ long: 'one', medium: 'two' })],
  ]
  for (const [i, [file, text]] of captions.entries()) {
    const png = await page.evaluate((index) => {
      const c = document.createElement('canvas')
      c.width = c.height = 128
      const ctx = c.getContext('2d')
      ctx.fillStyle = '#3333dd'
      ctx.fillRect(index * 5, 0, 88, 96)
      return c.toDataURL('image/png').split(',')[1]
    }, i)
    await writeFile(resolve(samples, file[0] + '.png'), Buffer.from(png, 'base64'))
    await writeFile(resolve(samples, file), text)
  }
  const { roots } = await api('/resources')
  const ref = roots.find((r) => r.name === 'mixed-001').ref
  const orig = roots.find((r) => r.role === 'data' && r.name === 'data').ref
  const save = (name, path) =>
    api('/library/save', {
      kind: 'dataset',
      name,
      payload: { 'data.directory': path, 'data.caption_format': 'auto' },
    })
  await save('混合图文', ref)
  await save('相同文件夹的备用配置', ref)
  await save('第二阶段样本', orig)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await loadNative(page, opts.native)
  const click = (name, scope = page) => scope.getByRole('button', { name, exact: true }).click()
  const fit = () => page.locator('button[title="适应视图 (F)"]').click()
  const task = async () => {
    await fit()
    await page.locator('.block.train header strong').click()
  }
  const choose = async (name) => {
    const dialog = page.locator('dialog.paths')
    await dialog
      .locator('.dataset-tabs button[aria-pressed="true"]')
      .filter({ hasText: '数据集管理' })
      .waitFor()
    await click('本地目录', dialog)
    await dialog.locator('.dataset-tabs button').first().click()
    await dialog.getByRole('textbox', { name: '搜索数据集名称或目录' }).fill(name)
    await dialog.locator('.dataset-choices strong').filter({ hasText: name }).waitFor()
    assert.equal(await dialog.locator('.dataset-choices strong').count(), 1)
    await page.screenshot({ path: 'local/dataset-picker.png' })
    await dialog.locator('.dataset-choices button').first().click()
    await dialog.waitFor({ state: 'hidden' })
  }
  const directory = page.locator('.block.subset [data-param="data.directory"] button.prop')
  await fit()
  await directory.getByText('第二阶段样本').waitFor()
  await directory.click()
  await choose('第二阶段样本')
  await task()
  const panel = page.locator('.inspector .data-stages')
  await panel.locator('.create-arrangement').click()
  const form = panel.locator('.stage-form')
  await form.locator('input[type=number]').nth(0).fill('1')
  await form.locator('input[type=number]').nth(1).fill('96')
  assert.equal(await form.locator('input[type=number]').last().inputValue(), '4')
  assert.equal(await form.locator('input[type=checkbox]').isChecked(), false)
  await page.screenshot({ path: 'local/dataset-create.png' })
  await click('生成并连接节点', form)
  await page.locator('.block.data_schedule').waitFor()
  assert.equal(await page.locator('.block.data_stage').count(), 2)
  assert.equal(await panel.locator('.shared').count(), 2)
  assert.equal(await page.locator('.block.subset').count(), 1)
  await panel.locator('.shared button').first().click()
  assert.equal(await page.locator('.block.subset').count(), 2)
  await page.locator('.inspector [id="in-data.directory"]').click()
  await choose('混合图文')
  await page.locator('.inspector [id="in-data.directory"]').getByText('混合图文').waitFor()
  await page.locator('.inspector [id="in-data.directory"]').click()
  const current = page.locator('dialog.paths .dataset-choices [aria-pressed="true"]')
  await current.waitFor()
  assert.equal(await current.count(), 1)
  assert.equal(await current.locator('strong').innerText(), '混合图文')
  await page.keyboard.press('Escape')
  await page.locator('dialog.paths').waitFor({ state: 'hidden' })
  await task()
  await page.locator('.block.subset').getByText('混合图文', { exact: true }).first().waitFor()
  const rows = panel.locator('.stage-list > div')
  assert.equal(await rows.count(), 2)
  assert.match(await rows.first().innerText(), /第 1 步[\s\S]*96[\s\S]*混合图文/)
  assert.match(await rows.last().innerText(), /2–4 步[\s\S]*64[\s\S]*第二阶段样本/)
  assert.equal(await page.locator('.inspector [id="in-training.max_steps"]').count(), 0)
  await page.screenshot({ path: 'local/dataset-schedule.png' })
  // Reopen the library file so the picker and schedule cannot rely on tab state.
  const name = '排布与混合标签'
  await page.keyboard.press('Control+s')
  const saveDialog = page.locator('dialog.entry-form')
  await saveDialog.getByLabel('名称', { exact: true }).fill(name)
  await click('保存', saveDialog)
  await saveDialog.waitFor({ state: 'detached' })
  await click('关闭页签 ' + name)
  await page.getByRole('tab', { name, exact: true }).waitFor({ state: 'detached' })
  await page.keyboard.press('Control+o')
  const picker = page.locator('dialog.new-workflow')
  await picker.locator('.shelf-list').getByText(name, { exact: true }).dblclick()
  await picker.waitFor({ state: 'hidden' })
  await task()
  assert.match(await rows.first().innerText(), /第 1 步[\s\S]*96[\s\S]*混合图文/)
  assert.match(await rows.last().innerText(), /2–4 步[\s\S]*64[\s\S]*第二阶段样本/)
  await rows.first().getByTitle('编辑结束步数').click()
  const end = page.locator('.inspector [id="in-data.end_step"]')
  assert.equal(await end.inputValue(), '1')
  await end.fill('4')
  await end.blur()
  assert.match(await rows.first().innerText(), /1–4 步[\s\S]*混合图文/)
  assert.match(await rows.last().innerText(), /第 5 步[\s\S]*第二阶段样本/)
  await page.locator('[title="撤销 (Ctrl Z)"]').click()
  assert.equal(await end.inputValue(), '1')
  await rows.last().getByTitle('编辑结束步数').click()
  const begin = page.locator('.inspector [id="in-data.start_step"]')
  assert.equal(await begin.inputValue(), '2')
  await begin.fill('3')
  await begin.blur()
  assert.match(await rows.first().innerText(), /1–2 步/)
  await page.locator('[title="撤销 (Ctrl Z)"]').click()
  assert.equal(await begin.inputValue(), '2')
  await page.locator('.inspector .dataset-stage-mode').getByRole('button', { name: '按轮次设置' }).click()
  assert.equal(await page.locator('.block.data_stage [data-param="data.end_epoch"]').count(), 2)
  assert.match(await rows.last().innerText(), /第 2 轮/)
  await page.locator('.inspector .dataset-stage-mode').getByRole('button', { name: '按步数设置' }).click()
  assert.match(await rows.last().innerText(), /2–4 步/)
  await page.locator('.topbar .primary').click()
  const check = page.locator('dialog.check')
  await check.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 60000 })
  assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
  assert.match(await check.locator('.submit-summary').innerText(), /96 → 64/)
  const table = check.locator('.dataset-summary')
  assert.equal(await table.locator('.stage-grid > div').count(), 2)
  assert.match(await table.innerText(), /混合图文/)
  assert.match(await table.innerText(), /第二阶段样本/)
  assert.match(await check.locator('.usage').innerText(), /混合图文/)
  const timeline = check.locator('.training-timeline')
  await timeline.locator('summary').click()
  assert.match(await timeline.locator('summary').innerText(), /4 步 · 3 轮/)
  await timeline.locator('.data-switches i').first().waitFor()
  assert.equal(await timeline.locator('.data-switches i').count(), 2)
  await page.screenshot({ path: 'local/dataset-timeline.png' })
  await timeline.locator('summary').click()
  await table.locator('summary').click()
  assert.match(await table.innerText(), /blue square/)
  await page.screenshot({ path: 'local/dataset-check.png' })
  await click('原生 TOML', check)
  const native = await check.locator('pre').innerText()
  assert.ok(native.includes('end_step'))
  await click('排队运行', check)
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  assert.equal(row.progress.step, 4)
  assert.equal(row.progress.epoch, 3)
  assert.equal(row.progress.data_stage_end, 4)
  assert.equal(row.progress.data_stage_start, 2)
  const snap = await api('/runs/' + id + '/snapshot')
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  assert.equal(actual.runtime.device, 'cpu')
  assert.equal(snap.native.trim(), native.trim())
  assert.deepEqual(actual.data, snap.config.data)
  assert.deepEqual(
    actual.data.stages.map(({ resolution, end_step }) => [resolution, end_step]),
    [
      [96, 1],
      [64, 4],
    ],
  )
  assert.deepEqual(
    actual.data.subsets.map((s) => s.caption_format),
    ['auto', 'auto'],
  )
  assert.equal(row.result.integrity, 'verified')
  console.log(
    'PASS managed names, direct selection, shared controls, stage conversion and undo, mixed captions, preflight and CPU submission',
  )
}, opts)
