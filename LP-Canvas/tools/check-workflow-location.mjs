import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

// Use an isolated, previously selected directory. The native picker remains
// disabled in automated browser runs, just like all other Canvas tests.
const home = await mkdtemp(resolve('local', 'location-'))
const external = join(home, '我的工作流 & 自定义')
await mkdir(external)
const run = (script) =>
  execFileSync(process.env.LP_PYTHON, ['-I', '-B', '-X', 'utf8', '-c', script, home, external], {
    windowsHide: true,
    encoding: 'utf8',
  })
run(`
from pathlib import Path
import sys
from lp_service.library import Library
from lp_service.resources import Roots
from lp_service.store import Store
from lp_service.workflow_location import change
home = Path(sys.argv[1])
roots = Roots(home)
index = Library(Store(home),roots).workflows
change(index,Path(sys.argv[2]),index.generation)
`)
await withPage(
  async (page, server) => {
    const { api } = await http(server)
    const name = '含空格 & 逗号, 本地分片'
    const button = (label, root = page) => root.getByRole('button', { name: label, exact: true })
    const dialog = page.locator('dialog.entry-form')
    await page.keyboard.press('Control+s')
    await dialog.getByLabel('名称', { exact: true }).fill(name)
    await button('保存', dialog).click()
    await dialog.waitFor({ state: 'detached' })
    const [row] = (await api('/library?kind=workflow')).items
    const previous = join(external, row.info.file)
    const dest = join(home, 'workflows', row.info.file)
    const data = await readFile(previous, 'utf8')
    await button('设置').click()
    await page.getByRole('tab', { name: '存储空间' }).click()
    const folder = page.getByRole('region', { name: '工作流存储' })
    await folder.getByText(external, { exact: true }).waitFor()
    assert.equal(await button('更改目录', folder).count(), 0)
    const reset = button('恢复默认目录', folder)
    await reset.click()
    const submit = button('迁移并使用', folder)
    await submit.waitFor()
    await button('取消', folder).click()
    assert.equal((await api('/workflow-storage')).directory, external)
    await mkdir(resolve(dest, '..'), { recursive: true })
    await writeFile(dest, 'untouched')
    await reset.click()
    await submit.click()
    await folder.getByRole('alert').filter({ hasText: '同名文件' }).waitFor()
    assert.equal(await readFile(dest, 'utf8'), 'untouched')
    assert.equal(await readFile(previous, 'utf8'), data)
    await writeFile(dest, data)
    await reset.click()
    await page.setViewportSize({ width: 360, height: 720 })
    assert.ok(await folder.evaluate((el) => el.scrollWidth <= el.clientWidth + 1))
    await submit.click()
    await folder.getByRole('status').filter({ hasText: '已迁移' }).waitFor()
    assert.equal((await api('/workflow-storage')).directory, join(home, 'workflows'))
    assert.equal(existsSync(previous), false)
    assert.equal(await readFile(dest, 'utf8'), data)
    const loaded = await api('/library/' + row.id)
    assert.equal(loaded.revision, row.revision)
    assert.equal(loaded.name, name)
    await page.keyboard.press('Escape')
    await page.setViewportSize({ width: 1440, height: 900 })
    const steps = page.locator('.block.train [data-param="training.max_steps"] input')
    await steps.fill('67')
    const result = page.waitForResponse('**/api/v1/library/save')
    await page.keyboard.press('Control+s')
    assert.ok((await result).ok())
    const saved = JSON.parse(await readFile(dest, 'utf8'))
    assert.equal(saved.nodes.find((n) => n.id === 'train').params['training.max_steps'], 67)
    assert.equal(existsSync(previous), false)
    console.log(
      'PASS custom directory after restart, reset, cancel, conflict, narrow layout and save to the new location',
    )
  },
  { home },
)
