// Isolated history and paused queue. No training subprocess or real shell window.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, mkdtemp } from 'node:fs/promises'
import { resolve } from 'node:path'
import { http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

await mkdir('local', { recursive: true })
const home = await mkdtemp(resolve('local', 'workflow-tools-'))
const seed = String.raw`
from pathlib import Path
from lp_service.store import Store, status
from lp_trainer import __version__
import json,sys
store=Store(Path(sys.argv[1]))
store.pause(True)
ids=[]
for i in range(5):
    name='同名任务' if i<2 else '队列 '+str(i-1)
    cfg=dict(output=dict(name=name,parent=str(store.home)), components=dict(base_model='moss_image_base',adapter='lora'),
       runtime=dict(device='cuda'),training=dict(learning_rate=0.0003,schedule='cosine',warmup_steps=6,
       min_lr_ratio=0.1,save_every=10,save_every_epochs=1,checkpoint_every=20,checkpoint_every_epochs=0,
       checkpoint_at_end=False,batch_size=i+1), sample=dict(enabled=True,prompts=['blue','green'],
       at_start=True,at_end=True,every_steps=30,every_epochs=0,width=512,height=512,steps=8))
    rec=dict(target='train',native='',sources={},identity=dict(engine=__version__,data='same',config='cfg',
        hashes={'model':'test'}),flow=dict(id='synthetic',nodes=[],edges=[]), config=cfg,
        plan=dict(total_steps=100,steps_per_epoch=25,total_epochs=4),start_step=0)
    k=store.enqueue('seed'+str(i),'x',rec,estimate=50+i)
    ids.append(k)
    if i<2:
        with store.connection(True) as db:
            metrics=dict(updated=100,trained_examples=(i+1)*100,update_seconds=50+i*50,
                          seconds=64+i*50,peak_allocated_mib=4096,peak_reserved_mib=5120)
            db.execute('UPDATE runs SET progress=? WHERE id=?',(json.dumps(dict(step=100,epoch=4,loss=0.02,lr=0.00003)),k))
            status(db,k,'succeeded',result=dict(metrics=metrics,exports=[],checkpoints=[],samples=[],issues=[],warnings=[]),
                   directory=str(store.home/('missing'+str(i))))
print(json.dumps(ids))
`
const ids = JSON.parse(
  execFileSync(process.env.LP_PYTHON, ['-I', '-B', '-X', 'utf8', '-c', seed, home], {
    windowsHide: true,
    encoding: 'utf8',
  }),
)

await withPage(
  async (page, server) => {
    const { api } = await http(server)
    const btn = (name, scope = page) => scope.getByRole('button', { name, exact: true })
    const shot = async (name) => {
      if (process.env.LP_LIGHT_TEST)
        await page.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, name + '.png') })
    }
    const widths = async (selector) =>
      assert.deepEqual(
        await page.evaluate(
          (s) =>
            [...document.querySelectorAll(s)]
              .filter((el) => el.clientWidth && el.scrollWidth > el.clientWidth + 2)
              .map((el) => [el.className, el.clientWidth, el.scrollWidth]),
          selector,
        ),
        [],
      )
    const side = page.locator('.inspector')
    const nav = page.locator('.nav-rail')
    const field = (scope, key) => scope.locator('[data-parameter="' + key + '"]')
    const panel = page.locator('.run-panel')
    const body = panel.locator('.run-body')
    const tab = (title) => btn(title, panel.locator('.run-head'))
    const filters = panel.locator('.queue-filters')
    // Keep a read open across a real queue refresh. A slow list must get to
    // finish even when the next poll arrives before its reply.
    async function delayedView(name, pattern) {
      const gate = Promise.withResolvers()
      const ready = Promise.withResolvers()
      let reads = 0
      const handler = async (route) => {
        reads++
        ready.resolve()
        await gate.promise
        await route.continue().catch(() => {})
      }
      await page.route(pattern, handler)
      try {
        await btn(name, filters).click()
        await ready.promise
        const refreshed = page.waitForResponse('**/api/v1/runs?limit=*')
        await panel.locator('[title="刷新任务"]').click()
        await (await refreshed).finished()
        await page.evaluate(
          () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))),
        )
        assert.equal(reads, 1, name + '请求被重复启动')
      } finally {
        gate.resolve()
        await page.unroute(pattern, handler)
      }
    }
    const row = (id) => panel.locator('[data-run="' + id + '"]')
    const choose = async (id) => {
      await row(id).click()
      await panel.locator('[data-current="' + id + '"]').waitFor()
    }
    const forbidden = []
    page.on('request', (request) => {
      if (request.method() === 'POST' && /\/runs(?:$|\/batch$|\/\w+\/live$)/.test(request.url()))
        forbidden.push(request.url())
    })
    await page.locator('.block.train header strong').first().click()
    const batch = 'training.batch_size'
    await field(side, batch).locator('.favorite-field').click()
    await side
      .locator(
        '[data-parameter="training.max_steps"] .favorite-field,[data-parameter="training.max_epochs"] .favorite-field',
      )
      .first()
      .click()
    await btn('常用参数', side).click()
    assert.equal(await side.locator('[data-favorite]').count(), 2)
    await side.locator('[data-favorite="training.duration"] button[title="上移"]').click()
    assert.equal(
      await side.locator('[data-favorite]').first().getAttribute('data-favorite'),
      'training.duration',
    )
    const batchInput = field(side, batch).locator('input')
    const prior = await batchInput.inputValue()
    await batchInput.fill('3')
    await batchInput.press('Tab')
    await shot('favorite-side')
    await widths('.inspector .pane-title,.favorite-fields,.favorite-fields .field')
    await btn('常用参数', side).click()
    assert.equal(await batchInput.inputValue(), '3')
    await page.keyboard.press('Control+z')
    assert.equal(await batchInput.inputValue(), prior)
    await btn('简洁配置', nav).click()
    await btn('常用参数', page.locator('.simple-index')).click()
    await page.locator('.simple-config .favorite-fields').waitFor()
    assert.equal(await page.locator('.simple-config [data-favorite]').count(), 2)
    await shot('favorite-simple')
    await btn('返回画布', page.locator('.simple-config')).click()
    await page.reload()
    await page.locator('.connection i.lit').waitFor()
    await btn('常用参数', side).click()
    await side.locator('[data-favorite="training.duration"]').waitFor()
    await page.locator('.panel-toggle').click()
    await btn('展开监视器').click()
    await delayedView('排队', '**/api/v1/queue/plan')
    const order = panel.locator('.queue-order')
    await order.locator('.waiting').first().waitFor()
    assert.match(await order.innerText(), /已暂停出队/)
    await btn('上移 队列 2', order).click()
    const expectFirst = async (id) => {
      await page.waitForFunction(
        (id) => document.querySelector('[data-waiting]')?.getAttribute('data-waiting') === id,
        id,
      )
      assert.equal((await api('/queue/plan')).waiting[0].id, id)
    }
    await expectFirst(ids[3])
    const handle = btn('拖动排序 队列 2', order)
    await handle.focus()
    await page.keyboard.press('Alt+ArrowDown')
    await expectFirst(ids[2])
    assert.ok(await handle.evaluate((node) => node === document.activeElement))
    await page.keyboard.press('Alt+ArrowUp')
    await expectFirst(ids[3])
    await btn('拖动排序 队列 3', order).dragTo(order.locator('.waiting').first())
    await expectFirst(ids[4])
    await shot('queue-order')
    await delayedView('历史', '**/api/v1/runs?history=true*')
    await choose(ids[0])
    await btn('收藏任务', body).click()
    await body.locator('button[aria-label="收藏任务"][aria-pressed=true]').waitFor()
    await btn('训练备注', body).click()
    await body.getByLabel('训练备注内容').fill('试验 1 · 预热 6 步')
    await btn('保存备注', body).click()
    await body.locator('.annotation-editor').waitFor({ state: 'hidden' })
    await btn('收藏', filters).click()
    await row(ids[0]).locator('.note-preview').waitFor()
    assert.equal(await panel.locator('.job').count(), 1)
    assert.equal((await api('/runs/' + ids[0])).annotation.note, '试验 1 · 预热 6 步')
    await btn('历史', filters).click()
    const search = panel.getByLabel('搜索训练记录')
    await search.fill('预热')
    await row(ids[0]).locator('.note-preview').waitFor()
    assert.equal(await panel.locator('.job').count(), 1)
    await search.fill('')
    await row(ids[1]).waitFor()
    await body.locator('.training-timeline summary').click()
    await body.locator('.calendar').waitFor()
    assert.match(await body.locator('.training-timeline').innerText(), /12 次/)
    await shot('training-timeline')
    // The English event name and count used to wrap into the next lane.
    for (const lang of ['en', 'zh-CN']) {
      await page.evaluate((newValue) => {
        window.dispatchEvent(new StorageEvent('storage', { key: 'lp.canvas.language', newValue }))
      }, lang)
      await page.locator('html[lang="' + lang + '"]').waitFor()
      const lanes = body.locator('.training-timeline .lane')
      assert.ok((await lanes.count()) >= 2)
      assert.ok(
        await lanes.evaluateAll((rows) =>
          rows.every((row) => {
            const lane = row.getBoundingClientRect()
            const label = row.querySelector('.row-label').getBoundingClientRect()
            return label.top >= lane.top - 1 && label.bottom <= lane.bottom + 1 && label.right <= lane.left
          }),
        ),
      )
    }
    await tab('对比').click()
    await body.getByText(/已固定当前记录/).waitFor()
    await choose(ids[1])
    await body.locator('.compare-fields').waitFor()
    assert.match(await body.locator('.run-compare').innerText(), /峰值已保留显存/)
    assert.match(await body.locator('.compare-fields').innerText(), /Batch Size|batch_size/)
    await shot('compare-runs')
    await widths('.run-panel,.run-head,.run-meta,.queue-filters,.queue-body,.run-compare')
    await page.setViewportSize({ width: 1024, height: 720 })
    await shot('compare-narrow')
    await widths('.run-panel,.run-head,.run-meta,.queue-filters,.queue-body,.run-compare')
    await page.setViewportSize({ width: 1440, height: 900 })
    if ((await api('/capabilities')).output_folder) {
      const result = page.waitForResponse((r) => r.url().endsWith('/open-folder'))
      await btn('打开输出目录', body).click()
      assert.equal((await result).status(), 409)
    }
    await panel.locator('[title="收起监视器"]').click()
    // Change only the browser response, never the paused workers or their commands.
    await btn('提示词管理', nav).click()
    const shelf = page.locator('.prompt-shelf')
    await btn('新建模板', shelf).click()
    const form = page.locator('.prompt-template-form')
    await form.getByLabel('模板名称').fill('临时采样测试')
    await form.getByLabel('模板正向提示词 1').fill('forest at dawn')
    await form.getByLabel('模板负向提示词').fill('library negative')
    await btn('保存模板', form).click()
    await shelf.locator('.detail').getByText('forest at dawn').waitFor()
    await btn('返回画布').click()
    const fake = '**/api/v1/runs/' + ids[3]
    const queued = await api('/runs/' + ids[3])
    await page.route(fake, (route) =>
      route.fulfill({
        json: {
          ...queued,
          status: 'running',
          stage: 'train',
          live: { revision: 1 },
          progress: { step: 23, epoch: 1, lr: 0.0003, loss: 0.1 },
        },
      }),
    )
    await page.locator('.panel-toggle').click()
    await choose(ids[3])
    await tab('指标').click()
    await body.locator('.training-timeline summary').click()
    await body.getByText(/下次第 25 步/).waitFor()
    await btn('训练控制', panel).click()
    const live = page.locator('.live-dialog')
    await btn('从提示词库选择', live).click()
    await shelf.locator('.detail').getByText('forest at dawn').waitFor()
    await btn('填入临时提示词', shelf).click()
    assert.equal(await live.getByLabel('临时提示词').inputValue(), 'forest at dawn')
    await widths('.live-dialog,.live-dialog section,.live-dialog small')
    await shot('live-prompt')
    await btn('返回监视器', live).click()
    await page.unroute(fake)
    await panel.locator('[title="收起监视器"]').click()
    await btn('设置', nav).click()
    await page.getByRole('tab', { name: '资源与服务' }).click()
    const settings = page.locator('.completion-settings')
    await settings.waitFor()
    assert.equal(await btn('关闭', settings).getAttribute('aria-pressed'), 'true')
    await shot('notice-settings')
    // Browser notification transport stub avoids showing a system dialog in unattended tests.
    await page.evaluate(() => {
      window.capturedNotices = []
      window.Notification = class {
        static permission = 'granted'
        static async requestPermission() {
          return 'granted'
        }
        constructor(_, opts) {
          window.capturedNotices.push(opts.body)
        }
      }
    })
    await btn('系统通知', settings).click()
    await settings.locator('button[aria-pressed=true]').filter({ hasText: '系统通知' }).waitFor()
    assert.deepEqual(await page.evaluate(() => window.capturedNotices), [])
    execFileSync(
      process.env.LP_PYTHON,
      [
        '-I',
        '-B',
        '-X',
        'utf8',
        '-c',
        `
from pathlib import Path
from lp_service.store import Store, status
import sys
store=Store(Path(sys.argv[1]))
with store.connection(True) as db:
    status(db,sys.argv[2],"succeeded")
`,
        home,
        ids[4],
      ],
      { windowsHide: true },
    )
    await page.waitForFunction(() => window.capturedNotices.length === 1, undefined, { timeout: 17000 })
    assert.match((await page.evaluate(() => window.capturedNotices))[0], /队列 3.+已完成/)
    await btn('关闭', settings).click()
    assert.equal(await btn('关闭', settings).getAttribute('aria-pressed'), 'true')
    assert.deepEqual(forbidden, [])
    assert.equal((await api('/queue/plan')).paused, true)
    console.log('Workflow favorites, run history, ordering, schedule and comparison verified')
  },
  { home },
)
