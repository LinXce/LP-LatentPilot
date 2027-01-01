import { withPage } from './with-engine.mjs'
import assert from 'node:assert/strict'
import { readFile, stat } from 'node:fs/promises'
import { resolve } from 'node:path'
const fixture = process.env.LP_FIXTURE
const args = fixture
  ? [
      '--imports',
      fixture,
      '--models',
      resolve(fixture, 'model'),
      '--data',
      resolve(fixture, 'data'),
      '--output',
      resolve(fixture, 'runs'),
    ]
  : []
await withPage(
  async (page) => {
    const pre = () => page.locator('.topbar .primary').click()
    const close = () => page.getByRole('button', { name: '返回画布' }).click()
    await pre()
    await page.locator('.check-tag.failed').waitFor()
    await page.locator('.check .outline').first().click()
    await page.locator('[id="in-data.directory"],[id="in-model.root"]').first().waitFor()
    await page.locator('[data-node=output] header').click()
    await page.locator('[id="in-output.parent"]').click()
    await page.locator('.path-list button').first().click()
    await page.getByRole('button', { name: '选用当前目录', exact: true }).click()
    assert.ok((await page.locator('.chosen-path').innerText()).includes('output'))
    if (!fixture) {
      console.log('PASS validation and resource binding without fixtures')
      return
    }
    await stat(resolve(fixture, 'run.toml'))
    await page.locator('.flowname').click()
    await page.getByText('导入原生配置').click()
    await page.locator('.modal input[type=file]').setInputFiles(resolve(fixture, 'run.toml'))
    await page.locator('[id=in-imports]').click()
    await page.locator('.path-list button').first().click()
    await page.getByRole('button', { name: '选用当前目录', exact: true }).click()
    await page.getByText('转为工作流').click()
    await page.locator('[data-node=runtime]').waitFor()
    await page.locator('[id="in-training.max_epochs"]').fill('5')
    await page.keyboard.press('Tab')
    assert.equal(await page.locator('[id="in-training.max_steps"]').isDisabled(), true)
    await pre()
    await page.locator('.check-tag.ready').waitFor()
    const totals = await page.locator('.totals strong').allInnerTexts()
    assert.deepEqual(totals, ['3', '2 步', '5', '10 步'])
    await page.screenshot({ path: 'local/check.png' })
    await page.getByText('生效参数', { exact: true }).click()
    await page.getByLabel('筛选生效参数').fill('training.max_epochs')
    assert.match(await page.locator('.source-row').innerText(), /5/)
    const promise = page.waitForEvent('download')
    await page.getByText('导出 TOML').click()
    const text = await readFile(await (await promise).path(), 'utf8')
    assert.ok(text.includes('max_epochs = 5') && !text.includes('max_steps'))
    await close()
    await page.locator('[id="in-training.max_epochs"]').fill('0')
    await page.keyboard.press('Tab')
    assert.equal(await page.locator('[id="in-training.max_steps"]').inputValue(), '4')
    for (const k of ['dataset', 'model']) {
      await page.locator('[data-node=' + k + '] header').click()
      await page.locator('.inspect-check').click()
      await page.locator('.check-tag.ready').waitFor()
      await close()
    }
    await page.locator('[data-node=dataset] header').click()
    await page.locator('[id="in-data.max_tokens"]').fill('4097')
    await page.keyboard.press('Tab')
    await pre()
    await page.locator('.check-tag.ready').waitFor()
    await page.getByText('原生 TOML', { exact: true }).click()
    const native = await page.locator('.check pre').innerText()
    assert.ok(native.includes('max_tokens = 4097') && native.includes('max_steps = 4'))
    await close()
    console.log(
      'PASS role browser, error focus, TOML import/export, epoch/step intent, 4097, data and model preflight',
    )
  },
  { args },
)
