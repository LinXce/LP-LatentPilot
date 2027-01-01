import assert from 'node:assert/strict'
import { mkdir, copyFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
const data = resolve(opts.home, 'data')
const nested = resolve(data, 'nested')
await mkdir(nested, { recursive: true })
for (const ext of ['png', 'txt']) {
  await copyFile(resolve(process.env.LP_FIXTURE, 'data', '0.' + ext), resolve(data, 'sample.' + ext))
  await copyFile(resolve(process.env.LP_FIXTURE, 'data', '1.' + ext), resolve(nested, 'detail.' + ext))
}
opts.args.push('--data', data)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const form = page.locator('.entry-form')
  const input = (name) => form.getByLabel(name, { exact: true })
  const save = button('保存', form)
  const format = input('文本标签格式')
  const bind = async () => {
    await form.locator('[id="in-data.directory"]').click()
    await input('已授权的绝对路径').fill(data)
    await button('使用路径', form).click()
    await form.locator('.paths').waitFor({ state: 'hidden' })
  }
  await loadNative(page, opts.native)
  await button('数据集管理').click()
  await button('新建数据集').click()
  await format.waitFor()
  await form.locator('[id="in-data.directory"]:focus').waitFor()
  for (const key of ['重复次数', '损失倍率', '水平翻转', '透明蒙版', '仅用于验证'])
    assert.equal(await input(key).count(), 0, key)
  assert.equal(await form.locator('.preset-options').count(), 2)
  assert.equal(await form.locator('.preset-options[open]').count(), 0)
  await form.locator('.preset-options summary').filter({ hasText: '独立蒙版' }).waitFor()
  assert.equal(await input('包含子目录').isChecked(), true)
  await input('包含子目录').uncheck()
  assert.ok(!(await input('文本标签前缀').isVisible()))
  assert.equal(await form.locator('.group-edit-head').count(), 0)
  assert.equal(await format.inputValue(), 'text')
  // Test the title, the label's former whitespace, the gap, both edges and the box.
  const box = await format.boundingBox()
  const open = () => format.evaluate((el) => el.matches(':open'))
  for (const [x, y] of [
    [12, -18],
    [box.width - 32, -22],
    [12, -4],
    [-2, 9],
    [box.width + 2, 8],
    [24, box.height + 2],
  ]) {
    await page.mouse.click(box.x + x, box.y + y)
    assert.equal(await open(), false, 'Unexpected picker at ' + x + ',' + y)
  }
  await page.mouse.click(box.x + box.width - 12, box.y + box.height / 2)
  assert.equal(await open(), true)
  await page.keyboard.press('Escape')
  await format.focus()
  await page.keyboard.press('Alt+ArrowDown')
  assert.ok(await open())
  await page.keyboard.press('Escape')
  await bind()
  assert.equal(await input('名称').inputValue(), 'data')
  await button('检查图片与文本标签', form).click()
  await form.getByText(/1 张图片/).waitFor()
  await save.click()
  await form.waitFor({ state: 'detached' })
  const first = async () => api('/library/' + (await api('/library?kind=dataset')).items[0].id)
  const only = await first()
  assert.equal(only.name, 'data')
  assert.deepEqual(only.payload, {
    'data.directory': only.payload['data.directory'],
    'data.recursive': false,
  })
  await button('编辑', page.locator('.shelf-detail')).click()
  assert.equal(await input('包含子目录').isChecked(), false)
  await button('取消', form).click()
  await form.waitFor({ state: 'detached' })
  console.log('PASS precise select target, keyboard and explicit nonrecursive save reads only the parent')
  await button('新建数据集').click()
  await input('名称').fill('标签组合')
  await bind()
  assert.equal(await input('名称').inputValue(), '标签组合')
  await format.selectOption('tags')
  const caption = form.locator('.preset-options summary').first()
  assert.equal(await input('包含子目录').isChecked(), true)
  await caption.click()
  await input('标签文件扩展名').selectOption('.caption')
  await input('文本标签前缀').fill('prefix, ')
  await input('文本标签后缀').fill(', suffix')
  assert.equal(await form.locator('.caption-example span').innerText(), 'prefix, sky, clouds, suffix')
  await format.selectOption('layout_json')
  assert.equal(await input('文本标签前缀').count(), 0)
  assert.equal(await input('水平翻转').count(), 0)
  await format.selectOption('fixed')
  assert.equal(await input('标签文件扩展名').count(), 0)
  await save.click()
  await form.getByText(/请填写固定提示词/).waitFor()
  assert.ok(await input('固定提示词').evaluate((e) => e === document.activeElement))
  await input('固定提示词').fill('scene')
  assert.equal(await form.locator('.caption-example span').innerText(), 'prefix, scene, suffix')
  await format.selectOption('tags')
  assert.equal(await input('标签文件扩展名').inputValue(), '.caption')
  await input('标签文件扩展名').selectOption('.txt')
  assert.equal(await input('文本标签前缀').inputValue(), 'prefix, ')
  assert.equal(await input('文本标签后缀').inputValue(), ', suffix')
  await caption.click()
  await button('复制数据集', form).click()
  await button('编辑数据集 1', form).click()
  await save.click()
  await form.getByText(/请选择数据目录/).waitFor()
  await form.locator('[id="in-data.directory"]:focus').waitFor()
  assert.equal(await input('包含子目录').isChecked(), true)
  await button('移除数据集', form).click()
  await button('确认移除', form).click()
  await button('检查图片与文本标签', form).click()
  await form.getByText(/2 张图片.*文本标签已配对/).waitFor()
  await save.click()
  await form.waitFor({ state: 'detached' })
  const combined = await first()
  assert.deepEqual(combined.payload, {
    'data.directory': only.payload['data.directory'],
    'data.caption_format': 'tags',
    'data.caption_extension': '.txt',
    'data.prefix': 'prefix, ',
    'data.suffix': ', suffix',
    'data.recursive': true,
  })
  console.log(
    'PASS mixed tag rules, fixed caption, layout restrictions, draft restoration and invalid hidden group focus',
  )
  await button('编辑', page.locator('.shelf-detail')).click()
  await format.waitFor()
  assert.equal(await format.inputValue(), 'tags')
  assert.match(await caption.innerText(), /已加前缀.*已加后缀/)
  assert.ok(!(await input('文本标签前缀').isVisible()))
  await caption.click()
  assert.ok(await input('包含子目录').isChecked())
  for (const width of [360, 320, 640, 1440]) {
    await page.setViewportSize({ width, height: width < 700 ? 680 : 900 })
    const overflow = await form
      .locator(
        '.modal-content,.group-fields,.entry-grid,.preset-options,.entry-field,.directory-heading,.single-actions',
      )
      .evaluateAll((els) =>
        els.filter((el) => el.scrollWidth > el.clientWidth + 1).map((el) => el.className),
      )
    assert.deepEqual(overflow, [], String(width))
  }
  console.log('PASS resource round-trip and responsive form bounds')
  await page.keyboard.press('Escape')
  await form.waitFor({ state: 'detached' })
  await page.getByLabel('只替换目录').uncheck()
  await button('应用目录与标签').click()
  await page.locator('.resource-window').waitFor({ state: 'detached' })
  const show = page.locator('[title="打开参数"]')
  if (await show.isVisible()) await show.click()
  const sidebar = page.locator('.inspector')
  const side = (key) => sidebar.locator('[id="in-data.' + key + '"]')
  assert.equal(await side('caption_format').inputValue(), 'tags')
  await side('repeats').fill('2')
  await side('repeats').press('Enter')
  await page.getByRole('button', { name: '收起更多参数' }).waitFor()
  assert.equal(await side('recursive').getAttribute('aria-checked'), 'true')
  for (const key of ['weight', 'flip', 'alpha_mask', 'validation_only'])
    assert.ok(await side(key).isVisible(), key)
  assert.equal(await side('prefix').inputValue(), 'prefix, ')
  assert.equal(await side('suffix').inputValue(), ', suffix')
  await side('caption_format').selectOption('layout_json')
  assert.equal(await side('prefix').isDisabled(), true)
  assert.equal(await side('suffix').inputValue(), '')
  assert.equal(await side('flip').isDisabled(), true)
  await side('caption_format').selectOption('tags')
  assert.equal(await side('prefix').inputValue(), 'prefix, ')
  assert.equal(await side('suffix').inputValue(), ', suffix')
  await button('收起更多参数', sidebar).click()
  await page.locator('.topbar .primary').click()
  const check = page.locator('dialog.check')
  await check.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 30000 })
  assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
  await button('原生 TOML', check).click()
  const text = await check.locator('pre').innerText()
  for (const part of [
    'caption_format = "tags"',
    'prefix = "prefix, "',
    'suffix = ", suffix"',
    'repeats = 2',
    'recursive = true',
  ])
    assert.ok(text.includes(part), part)
  assert.ok(!text.includes('fixed_caption'))
  console.log('PASS applied resource, caption format switching, affixes and preflight TOML')
}, opts)
