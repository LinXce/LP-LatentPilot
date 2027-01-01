import assert from 'node:assert/strict'
import { mkdir, mkdtemp } from 'node:fs/promises'
import { resolve } from 'node:path'
import { http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const home = await mkdtemp(resolve('local', 'prompt-test-'))
const models = resolve(home, 'models')
await mkdir(models)
await withPage(
  async (page, server) => {
    const { api } = await http(server)
    const btn = (name, scope = page) => scope.getByRole('button', { name, exact: true })
    const input = (name, scope = page) => scope.getByLabel(name, { exact: true })
    const capture = async (name) => {
      if (process.env.LP_LIGHT_TEST)
        await page.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, name + '.png') })
    }
    const nav = page.locator('.nav-rail')
    const shelf = page.locator('.prompt-shelf')
    const inspector = page.locator('.inspector')
    const form = page.locator('.prompt-template-form')
    const preview = shelf.locator('.detail')
    const sampler = page.locator('.block.sample [data-param="sample.enabled"] [role="switch"]')
    const token = '河边晨光'
    const calls = []
    page.on('request', (req) => {
      if (req.method() === 'POST') calls.push(req.url().split('/api/v1').at(-1))
    })
    await btn('提示词管理', nav).click()
    await shelf.getByText('保存常用的采样提示词', { exact: true }).waitFor()
    await btn('新建模板', shelf).click()
    await input('模板名称', form).fill(token)
    await input('第 1 条宽度', form).fill('768')
    await btn('按行添加', form).click()
    await input('批量提示词', form).fill('warm river\n\npine trees')
    await btn('添加 2 条', form).click()
    await input('第 2 条高度', form).fill('513')
    await input('模板负向提示词', form).fill('watermark')
    await btn('保存模板', form).click()
    assert.match(await form.getByRole('alert').innerText(), /16/)
    await input('第 2 条高度', form).fill('512')
    await capture('prompt-form')
    await btn('保存模板', form).click()
    await preview.getByText('pine trees').waitFor()
    const search = input('搜索提示词模板', shelf)
    await page.keyboard.press('Control+f')
    assert.ok(await search.evaluate((el) => document.activeElement === el))
    await search.fill('河边 WATERMARK pine')
    await shelf.getByText('正在读取提示词…').waitFor({ state: 'hidden' })
    await preview.getByText('pine trees').waitFor()
    await capture('prompts')
    assert.equal(await shelf.locator('.entries button').count(), 1)
    await search.press('ArrowDown')
    assert.ok(await shelf.locator('.entries button').evaluate((el) => document.activeElement === el))
    await page.keyboard.press('ArrowUp')
    assert.ok(await search.evaluate((el) => document.activeElement === el))
    await page.keyboard.press('Escape')
    assert.equal(await search.inputValue(), '')
    await preview.getByText('pine trees').waitFor()
    await btn('设置', nav).click()
    await btn('返回提示词管理').click()
    await preview.getByText('pine trees').waitFor()
    await btn('返回画布').click()
    await page.locator('.block.prompts header strong').first().click()
    const original = await input('采样提示词 1', inspector).inputValue()
    const pick = async () => {
      await btn('提示词库', inspector).click()
      await preview.getByText('pine trees').waitFor()
    }
    await btn('从提示词库选用').click()
    await preview.getByText('pine trees').waitFor()
    await capture('prompt-pick')
    await btn('替换', shelf).click()
    assert.equal(await input('采样提示词 2', inspector).inputValue(), 'pine trees')
    assert.equal(await input('图片 2 高度', inspector).inputValue(), '512')
    assert.equal(await sampler.getAttribute('aria-checked'), 'false')
    await page.keyboard.press('Control+z')
    assert.equal(await input('采样提示词 1', inspector).inputValue(), original)
    await pick()
    await btn('取消全选', shelf).click()
    await btn('仅替换负向词', shelf).click()
    assert.equal(await input('采样提示词 1', inspector).inputValue(), original)
    await btn('存为模板', inspector).click()
    assert.equal(await input('模板负向提示词', form).inputValue(), 'watermark')
    await page.keyboard.press('Escape')
    await form.waitFor({ state: 'detached' })
    await page.keyboard.press('Control+z')
    await pick()
    await input('选择第 1 条', shelf).uncheck()
    await page.keyboard.press('Control+f')
    assert.ok(await search.evaluate((el) => document.activeElement === el))
    const highlighted = shelf.locator('.entries button[aria-pressed=true]')
    const reads = []
    function record(req) {
      if (/\/library\/[0-9a-f]{32}$/.test(req.url())) reads.push(req.url())
    }
    page.on('request', record)
    await highlighted.click()
    await highlighted.press('Enter')
    await preview.getByText('pine trees').waitFor()
    page.off('request', record)
    assert.equal(await input('选择第 1 条', shelf).isChecked(), false, 'repeat selection preserves checks')
    assert.deepEqual(reads, [])
    console.log('PASS scoped search, keyboard focus and retained prompt selection without another read')
    await btn('追加', shelf).click()
    await shelf.waitFor({ state: 'detached' })
    assert.equal(await input('采样提示词 1', inspector).inputValue(), original)
    assert.equal(await input('采样提示词 2', inspector).inputValue(), 'pine trees')
    await capture('prompt-node')
    await btn('存为模板', inspector).click()
    assert.notEqual(await input('模板负向提示词', form).inputValue(), 'watermark')
    await input('模板名称', form).fill('画布副本')
    await btn('保存模板', form).click()
    await form.waitFor({ state: 'detached' })
    await btn('提示词管理', nav).click()
    await preview.getByText('pine trees').waitFor()
    // Hold the second preview until the user has returned to the first.
    // A late response must never change the template that will be edited.
    const entries = shelf.locator('.entries button')
    const saved = entries.filter({ hasText: token })
    const copy = entries.filter({ hasText: '画布副本' })
    assert.equal(await saved.getAttribute('aria-pressed'), 'true')
    const gate = Promise.withResolvers()
    const complete = Promise.withResolvers()
    const detail = /\/library\/[0-9a-f]{32}$/
    await page.route(
      detail,
      async (route) => {
        try {
          const response = await route.fetch()
          await gate.promise
          await route.fulfill({ response })
        } finally {
          complete.resolve()
        }
      },
      { times: 1 },
    )
    try {
      const start = page.waitForRequest(detail)
      await copy.click()
      await start
      await saved.click()
      await preview.getByText('warm river').waitFor()
    } finally {
      gate.resolve()
    }
    await complete.promise
    await page.evaluate(
      () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
    )
    assert.equal(await saved.getAttribute('aria-pressed'), 'true')
    assert.equal(await preview.getByText('warm river').count(), 1)
    assert.equal(await shelf.getByRole('alert').count(), 0)
    console.log('PASS delayed template read cannot replace the selected preview')
    await btn('新建模板', shelf).click()
    await input('模板名称', form).fill('草稿')
    await page.keyboard.press('Escape')
    await btn('继续编辑', form).click()
    assert.equal(await input('模板名称', form).inputValue(), '草稿')
    await page.keyboard.press('Escape')
    await btn('放弃修改', form).click()
    await btn('编辑', shelf).click()
    await input('模板名称', form).fill('清晨')
    await input('模板正向提示词 2', form).fill('misty forest')
    await btn('保存模板', form).click()
    await preview.getByText('misty forest').waitFor()
    await page.setViewportSize({ width: 420, height: 780 })
    await capture('prompt-narrow')
    assert.ok(await shelf.evaluate((el) => el.scrollWidth <= el.clientWidth + 1))
    await page.setViewportSize({ width: 1440, height: 900 })
    const root = (await api('/resources')).roots.find((r) => r.role === 'models')
    await api('/library/save', {
      name: '本机模型',
      kind: 'model',
      payload: { 'components.base_model': 'moss_image_base', 'model.root': root.ref },
    })
    await btn('生图采样', nav).click()
    const sampling = page.locator('.sampling-page')
    await input('正向提示词', sampling).waitFor()
    await input('种子', sampling).fill('77')
    await btn('提示词库', sampling).click()
    await preview.getByText('misty forest').waitFor()
    await input('选择第 2 条', shelf).check()
    await btn('替换', shelf).click()
    assert.equal(await input('正向提示词', sampling).inputValue(), 'misty forest')
    assert.equal(await input('负向提示词', sampling).inputValue(), 'watermark')
    assert.equal(await input('高度 1', sampling).inputValue(), '512')
    assert.equal(await input('种子', sampling).inputValue(), '77')
    await capture('prompt-sampling')
    await btn('提示词管理', nav).click()
    await preview.getByText('misty forest').waitFor()
    await btn('删除提示词模板', shelf).click()
    await btn('确认删除', shelf).click()
    await preview.getByText('pine trees').waitFor()
    await btn('训练画布', nav).click()
    await page.locator('.block.prompts [data-param="sample.prompts"] .prop').click()
    const editor = page.locator('.card-editor')
    assert.equal(await input('采样提示词 2', editor).inputValue(), 'pine trees')
    await btn('提示词库', editor).click()
    await preview.getByText('pine trees').waitFor()
    await page.keyboard.press('Escape')
    await shelf.waitFor({ state: 'detached' })
    await page.keyboard.press('Escape')
    await editor.waitFor({ state: 'detached' })
    await page.locator('.expand-right').click()
    assert.equal(await input('采样提示词 2', inspector).inputValue(), 'pine trees')
    assert.equal(await sampler.getAttribute('aria-checked'), 'false')
    assert.equal((await api('/library?kind=preset&node_kind=prompts')).total, 1)
    assert.equal(
      calls.some((path) => /^\/(runs|sampling|checks)/.test(path)),
      false,
    )
    console.log(
      'PASS prompt management, size validation, content search, undo, append, snapshot isolation, single sample and no execution',
    )
  },
  { home, args: ['--models', models] },
)
