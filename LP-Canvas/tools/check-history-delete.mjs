// Isolated, paused service. Deleting records must never modify model files.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

await mkdir('local', { recursive: true })
const home = await mkdtemp(resolve('local', 'delete-history-'))
const example = resolve(home, 'keep.safetensors')
await writeFile(example, 'keep')
const seed = String.raw`
from pathlib import Path
from lp_service.store import Store, status
from lp_service.run_management import annotate
from lp_trainer import __version__
import json,sys
store=Store(Path(sys.argv[1]))
store.pause(True)
ids=[]
for i in range(56):
    name='目标任务 '+str(i) if i<52 else '同名任务'
    cfg=dict(output=dict(name=name,parent=str(store.home)), components=dict(base_model='moss_image_base',adapter='lora'),
       runtime=dict(device='cpu'),training=dict(batch_size=1),sample=dict(enabled=False))
    rec=dict(target='train',native='',sources={},identity=dict(engine=__version__,data='data',config='cfg'),
        flow=dict(id='fixture',nodes=[],edges=[]),config=cfg,
        plan=dict(total_steps=100,steps_per_epoch=25,total_epochs=4),start_step=0)
    k=store.enqueue('task'+str(i),'x',rec)
    ids.append(k)
    if i<54:
        with store.connection(True) as db:
            status(db,k,('succeeded','failed','interrupted','stopped')[i%4])
    if i in (51,55):
        annotate(store,k,dict(revision=0,starred=True))
print(json.dumps(ids))
`
const keys = JSON.parse(
  execFileSync(process.env.LP_PYTHON, ['-I', '-B', '-X', 'utf8', '-c', seed, home], {
    encoding: 'utf8',
    windowsHide: true,
  }),
)
await withPage(
  async (page, server) => {
    const { api } = await http(server)
    const queue = page.locator('.queue-body')
    const panel = page.locator('.run-panel')
    const row = (id) => queue.locator('[data-run="' + id + '"]')
    const button = (root, name) => root.getByRole('button', { name, exact: true })
    const click = (name) => button(queue, name).click()
    const dialog = page.getByRole('dialog', { name: '删除历史记录' })
    const all = queue.getByRole('checkbox', { name: '全选筛选结果' })
    const keep = new Set([keys[25], ...keys.slice(52)])
    const screenshot = async (name, root = queue) => {
      if (process.env.LP_LIGHT_TEST)
        await root.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, name + '.png') })
      for (const selector of [
        '.run-panel',
        '.queue-body',
        '.history-actions',
        '.history-tools',
        '.queue-filters',
      ]) {
        assert.equal(
          await page
            .locator(selector)
            .evaluateAll((els) => els.some((el) => el.scrollWidth > el.clientWidth + 1)),
          false,
          selector,
        )
      }
    }
    let writes = 0
    page.on('request', (r) => {
      if (r.url().endsWith('/runs/history/delete')) writes++
    })
    await page.locator('.panel-toggle').click()
    await button(panel, '展开监视器').click()
    await click('收藏')
    await row(keys[55]).waitFor()
    await click('多选')
    assert(await row(keys[55]).isDisabled())
    await row(keys[51]).click()
    assert.equal(await all.getAttribute('aria-checked'), 'true')
    await all.click()
    await queue.getByText('已选 0', { exact: true }).waitFor()
    const search = queue.getByRole('searchbox')
    await page.keyboard.press('Control+f')
    assert.ok(await search.evaluate((el) => el === document.activeElement))
    await search.fill('同名任务')
    await row(keys[51]).waitFor({ state: 'detached' })
    await row(keys[55]).waitFor()
    assert.ok(await all.isDisabled())
    await search.press('Escape')
    assert.equal(await search.inputValue(), '')
    assert.equal(await panel.locator('.resize-monitor').getAttribute('aria-pressed'), 'true')
    await row(keys[51]).waitFor()
    await all.click()
    await queue.getByText('已选 1', { exact: true }).waitFor()
    await queue.getByRole('checkbox', { name: '全选筛选结果' }).press('Escape')
    await click('历史')
    await click('多选')
    await search.fill('目标')
    await row(keys[51]).waitFor()
    // Moving focus alone must not check a record or open a different job.
    const current = await panel.locator('.run-body').getAttribute('data-current')
    await search.press('ArrowDown')
    assert.ok(await row(keys[51]).evaluate((item) => item === document.activeElement))
    await page.keyboard.press('ArrowDown')
    assert.ok(await row(keys[50]).evaluate((item) => item === document.activeElement))
    await page.keyboard.press('End')
    assert.ok(
      await queue
        .locator('.job')
        .last()
        .evaluate((item) => item === document.activeElement),
    )
    await page.keyboard.press('Home')
    assert.ok(await row(keys[51]).evaluate((item) => item === document.activeElement))
    await page.keyboard.press('ArrowUp')
    assert.ok(await search.evaluate((el) => el === document.activeElement))
    assert.equal(await panel.locator('.run-body').getAttribute('data-current'), current)
    assert.equal(await all.getAttribute('aria-checked'), 'false')
    await all.focus()
    await all.press('Control+a')
    await queue.getByText('已选 52', { exact: true }).waitFor()
    await all.click()
    await queue.getByText('已选 0', { exact: true }).waitFor()
    await all.click()
    await queue.getByText('已选 52', { exact: true }).waitFor()
    await queue.locator('[title="下一页"]').click()
    await row(keys[25]).click()
    await queue.getByText('已选 51', { exact: true }).waitFor()
    assert.equal(await all.getAttribute('aria-checked'), 'mixed')
    await screenshot('delete-selected')
    await page.setViewportSize({ width: 700, height: 650 })
    await screenshot('delete-small')
    await page.setViewportSize({ width: 1220, height: 760 })
    await click('删除')
    await button(dialog, '删除 51 条记录').waitFor()
    await dialog.getByText('包含 1 条收藏记录').waitFor()
    await screenshot('delete-confirm', dialog)
    await button(dialog, '取消').click()
    await dialog.waitFor({ state: 'hidden' })
    assert.equal(writes, 0)
    await click('删除')
    await button(dialog, '删除 51 条记录').waitFor()
    await api('/runs/' + keys[4] + '/annotation', { revision: 0, starred: true })
    await button(dialog, '删除 51 条记录').click()
    await dialog.getByRole('alert').waitFor()
    assert.equal((await api('/runs')).total, 56)
    await button(dialog, '返回列表').click()
    await click('删除')
    await dialog.getByText('包含 2 条收藏记录').waitFor()
    await button(dialog, '删除 51 条记录').click()
    await dialog.waitFor({ state: 'hidden' })
    await button(queue, '多选').waitFor()
    await row(keys[25]).waitFor()
    assert.deepEqual(new Set((await api('/runs')).runs.map((x) => x.id)), keep)
    await search.fill('')
    await row(keys[52]).click()
    await panel.locator('[data-current="' + keys[52] + '"]').waitFor()
    await button(panel, '删除历史记录').click()
    await button(dialog, '删除 1 条记录').click()
    await dialog.waitFor({ state: 'hidden' })
    await row(keys[52]).waitFor({ state: 'detached' })
    await panel.locator('[data-current="' + keys[52] + '"]').waitFor({ state: 'detached' })
    assert.equal((await api('/runs/' + keys[53])).id, keys[53])
    await click('多选')
    await row(keys[53]).click()
    await search.fill('不存在')
    await queue.getByText('已选 0', { exact: true }).waitFor()
    await search.fill('')
    await row(keys[53]).waitFor()
    await all.click()
    await queue.getByText('已选 2', { exact: true }).waitFor()
    await click('删除')
    await button(dialog, '删除 2 条记录').click()
    await queue.getByText('还没有结束的训练').waitFor()
    assert.equal(writes, 4)
    await page.reload()
    await page.locator('.panel-toggle').waitFor()
    if (!(await queue.isVisible())) await page.locator('.panel-toggle').click()
    await click('历史')
    await queue.getByText('还没有结束的训练').waitFor()
    const rest = await api('/runs')
    assert.equal(rest.total, 2)
    assert.ok(rest.runs.every((r) => r.status === 'queued'))
    assert.equal((await api('/queue/plan')).paused, true)
    assert.equal(await readFile(example, 'utf8'), 'keep')
    console.log(
      'PASS historical deletion, cross-page search, starred and active protection, stale review, refresh and local file retention',
    )
  },
  { home },
)
