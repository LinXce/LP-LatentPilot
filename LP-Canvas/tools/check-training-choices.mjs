import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { fixture, http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  await api('/queue', { paused: true })
  const base = (await api('/resources')).roots.find((r) => r.role === 'imports').ref
  const flow = await api('/workflows/import', { base, native: opts.native })
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const dialog = page.locator('dialog.training-choices')
  const form = page.locator('dialog.prepare')
  const picker = button('自动选参', form)
  const learning = dialog.getByRole('checkbox', { name: '优化器与学习率' })
  const duration = dialog.getByRole('checkbox', { name: '训练时长' })
  const close = async () => {
    await page.keyboard.press('Escape')
    await form.waitFor({ state: 'detached' })
  }
  const posted = []
  const suggestions = []
  page.on('request', (req) => {
    if (req.method() !== 'POST') return
    if (req.url().endsWith('/runs')) posted.push(req.postDataJSON())
    if (req.url().endsWith('/training/choices')) suggestions.push(req.postDataJSON())
  })
  await page.evaluate((w) => {
    localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w))
    localStorage.setItem('lp.canvas.theme', 'dark')
    localStorage.setItem('lp.canvas.design', 'minimal')
  }, flow)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const open = async () => {
    await button('训练准备').first().click()
    await picker.click()
    await dialog.locator('.basis').waitFor()
  }
  await open()
  assert.equal(await learning.isChecked(), true)
  assert.equal(await duration.isChecked(), false)
  assert.equal(await dialog.getByText(/实际层数与模板不同/).count(), 2)
  assert.match(await dialog.innerText(), /FP32/)
  assert.match(await dialog.locator('.diff').filter({ hasText: '训练总量' }).innerText(), /4 步/)
  for (const width of [365, 1280]) {
    await page.setViewportSize({ width, height: 810 })
    assert.equal(
      await dialog.evaluate((el) =>
        Array.from(el.querySelectorAll('.modal-content,.choice-tool,.diff,footer')).every(
          (e) => e.scrollWidth <= e.clientWidth + 1,
        ),
      ),
      true,
    )
    if (process.env.LP_LIGHT_TEST)
      await dialog.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, 'advice-' + width + '.png') })
  }
  await button('返回训练准备', dialog).click()
  assert.equal(await picker.evaluate((b) => b === document.activeElement), true)
  await picker.click()
  await dialog.locator('.basis').waitFor()
  await learning.uncheck()
  assert.equal(await button('应用所选', dialog).isDisabled(), true)
  await learning.check()
  await button('应用所选', dialog).click()
  await form.waitFor()
  assert.equal(posted.length, 0)
  await close()
  await page.keyboard.press('Control+z')
  await open()
  assert.equal(await learning.isChecked(), true)
  assert.deepEqual(suggestions.at(-1).flow.nodes, suggestions[0].flow.nodes)
  await button('应用所选', dialog).click()
  await form.waitFor()
  await close()
  assert.equal(posted.length, 0)
  await button('预检并运行').click()
  await page.locator('[data-status=queued]').waitFor({ timeout: 40000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const saved = await api('/runs/' + id + '/snapshot')
  assert.equal(posted.length, 1)
  assert.deepEqual(saved.flow, posted[0].flow)
  assert.equal(saved.config.runtime.device, 'cpu')
  assert.equal(saved.config.training.precision, 'fp32')
  assert.equal(saved.config.training.optimizer, 'muon')
  assert.equal(saved.config.training.learning_rate, 0.00005)
  assert.equal(saved.config.training.warmup_steps, 1)
  assert.equal(saved.config.training.max_steps, 4)
  assert.equal(saved.config.training.gradient_accumulation_steps, 2)
  assert.equal(saved.config.lora.rank, 4)
  assert.equal(saved.config.lora.alpha, 4)
  assert.equal((await api('/runs/' + id)).status, 'queued')
  console.log(
    'PASS training choices, mobile/dark, one undo, model depth lock, paused snapshot matches preview',
  )
}, opts)
