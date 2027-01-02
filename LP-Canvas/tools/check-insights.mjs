import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdir, mkdtemp, readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'

const spec = JSON.parse(await readFile('tests/contract-v1.json', 'utf8'))
await mkdir('local', { recursive: true })
const home = await mkdtemp(resolve('local', 'qa-insights-'))
const seed = spawnSync(
  process.env.LP_PYTHON,
  [
    '-I',
    '-B',
    '-X',
    'utf8',
    '-c',
    `
import sys, time
from pathlib import Path
from lp_service.store import Store, dump
store = Store(Path(sys.argv[1]))
key, now = 'a'*32, time.time()
plan = dict(total_steps=2600, total_epochs=26, steps_per_epoch=100)
def data(i):
    return dict(**plan, step=i, epoch=(i+99)//100, lr=1e-5+i*1e-15, grad_norm=2,
                loss=9 if i == 11 else (i%17)/20, it_per_sec=2, images_per_sec=2,
                eta_seconds=0, **({'validation_loss':1/i} if i in (200,2400) else {}))
with store.connection(True) as db:
    db.execute("""INSERT INTO runs(id, request, digest, created, updated, name, target, device,
               base_model, adapter, status, seq, progress, plan, workflow, engine, start_step)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
               (key,key,key,now,now,"曲线回放","train","cpu","moss_image_base","lora",
                "succeeded",2600,dump(data(2600)),dump(plan),"history","test",0))
    db.executemany("INSERT INTO events VALUES(?,?,?,?,?)",
                   ((key,i,now,"progress",dump(data(i))) for i in range(1,2601)))
`,
    home,
  ],
  { encoding: 'utf8', windowsHide: true },
)
assert.equal(seed.status, 0, seed.stderr)

async function streamTest(page) {
  // A finished replay with live updates injected at the browser boundary.
  await page.evaluate(() => {
    window.EventSource = class extends EventTarget {
      constructor() {
        super()
        window.currentStream = this
        window.sendUpdate = (data) =>
          this.onmessage(new MessageEvent('message', { data: JSON.stringify(data) }))
      }
      close() {
        this.closed = true
      }
    }
  })
  await page.route(/\/runs(?:\?|\/[a-z0-9]+$)/, async (route) => {
    const response = await route.fetch()
    const json = await response.json()
    for (const row of json.runs ?? [json]) {
      row.status = 'running'
      row.plan.total_steps = 5000
      row.progress.total_steps = 5000
    }
    await route.fulfill({ response, json })
  })
  await page.locator('.panel-toggle').click()
  const steps = page.locator('.spark .steps')
  await steps.getByText('步 1', { exact: true }).waitFor()
  const advance = async (start, count) =>
    page.evaluate(
      async ([start, count]) => {
        for (let i = start; i < start + count; i += 100) {
          window.sendUpdate(
            Array.from({ length: 100 }, (_, n) => ({
              seq: i + n,
              event: 'progress',
              step: i + n,
              epoch: Math.ceil((i + n) / 100),
              total_steps: 5000,
              lr: 0.01,
              loss: i + n === 2801 ? 16 : 2,
              grad_norm: 3,
              images_per_sec: 3,
              it_per_sec: 2,
            })),
          )
          await new Promise((r) => requestAnimationFrame(r))
        }
      },
      [start, count],
    )
  await advance(2601, 1100)
  assert.deepEqual(await steps.locator('span').allTextContents(), ['步 1', '3700'])
  assert.equal(await page.locator('.spark .range span').first().textContent(), '16.00')
  const button = (name) => page.getByRole('button', { name, exact: true })
  await button('放大横坐标').click()
  const previous = await steps.innerText()
  await advance(3701, 100)
  assert.equal(await steps.innerText(), previous)
  await button('跟随最新记录').click()
  await advance(3801, 200)
  assert.equal(await steps.locator('span').last().textContent(), '4000')
  await button('显示全部记录').click()
  assert.deepEqual(await steps.locator('span').allTextContents(), ['步 1', '4000'])
  assert.equal(await page.locator('.spark .range span').first().textContent(), '16.00')
  console.log('PASS history across live windows, retained peak, fixed view and follow')
  await page.evaluate(() => {
    window.staleStream = window.currentStream
    window.staleStream.onmessage(new MessageEvent('message', { data: '[{' }))
  })
  assert.ok(await page.evaluate(() => window.staleStream.closed))
  await page.waitForFunction(() => window.currentStream !== window.staleStream)
  await steps.getByText('2600', { exact: true }).waitFor()
  await page.evaluate(() => {
    const data = JSON.stringify([{ seq: 2601, event: 'progress', step: 4999 }])
    window.staleStream.onmessage(new MessageEvent('message', { data }))
  })
  await advance(2601, 100)
  assert.equal(await steps.locator('span').last().textContent(), '2700')
  console.log('PASS malformed stream reconnects to the authoritative snapshot and ignores late frames')
  await button('日志').click()
  const lines = page.locator('.log-line small')
  await button('前 120 条').click()
  await lines
    .last()
    .filter({ hasText: /^2580$/ })
    .waitFor()
  await advance(2701, 100)
  assert.equal(await lines.last().innerText(), '2580')
  await button('后 120 条').click()
  await lines
    .first()
    .filter({ hasText: /^2581$/ })
    .waitFor()
  assert.equal(await lines.last().innerText(), '2600')
  assert.ok(await button('后 120 条').isEnabled())
  await button('返回最新').click()
  await lines
    .last()
    .filter({ hasText: /^2800$/ })
    .waitFor()
  assert.ok(await button('后 120 条').isDisabled())
  console.log('PASS historical pages stay fixed while the live log advances')
}

await withPage(
  async (page) => {
    const btn = (name) => page.getByRole('button', { name, exact: true })
    const el = (selector) => page.locator(selector)
    const node = (kind) => el('.block.' + kind + ' header').first()
    const details = el('.inspector .optional-parameters')
    await btn('收起更多参数').waitFor()
    const inputs = el('.inspector .module-bar [aria-expanded]')
    assert.equal(await inputs.getAttribute('aria-expanded'), 'true')
    await inputs.click()
    assert.equal(await inputs.getAttribute('aria-expanded'), 'false')
    assert.equal(await details.getAttribute('aria-expanded'), 'true')
    const mode = el('.inspector .parameter-mode').first()
    assert.equal(await mode.evaluate((e) => getComputedStyle(e).borderStyle), 'solid')
    assert.equal(await mode.locator('button[aria-pressed=true]').count(), 1)
    assert.equal(await mode.locator('button[aria-pressed=false]').count(), 1)
    await details.click()
    await node('model').click()
    assert.equal(await details.getAttribute('aria-expanded'), 'true')
    assert.equal(await inputs.getAttribute('aria-expanded'), 'true')
    await node('train').click()
    assert.equal(await details.getAttribute('aria-expanded'), 'false')
    await btn('设置').click()
    const picker = page.getByLabel('界面字体')
    await picker.selectOption('classic')
    await page.keyboard.press('Escape')
    await page.reload()
    await el('.connection i.lit').waitFor()
    await node('train').click()
    assert.equal(await details.getAttribute('aria-expanded'), 'false')
    assert.equal(await inputs.getAttribute('aria-expanded'), 'false')
    assert.match(await page.evaluate(() => getComputedStyle(document.body).fontFamily), /YaHei/)
    await details.click()
    await btn('设备监控').click()
    await el('.device-pop article').first().waitFor()
    assert.match(await el('.device-pop').innerText(), /系统内存/)
    await page.keyboard.press('Escape')
    await el('.device-pop').waitFor({ state: 'hidden' })
    console.log('PASS expanded sections, per-node collapse, mode border, local font, device summary')
    const pages = []
    page.on('response', (res) => {
      const q = new URL(res.url()).searchParams
      if (q.get('curve') === 'true' && res.ok()) pages.push(q)
    })
    await page.route(
      /\/events\?.*curve=true/,
      (route) => route.fulfill({ status: 503, json: { error: { message: 'offline' } } }),
      { times: 1 },
    )
    await el('.panel-toggle').click()
    await btn('部分记录未加载 · 重试').click()
    const grip = el('.run-panel .resize-grip.top')
    const height = async () => Math.round((await el('.run-panel').boundingBox()).height)
    await grip.waitFor()
    const before = await height()
    const begin = async (delta) => {
      const { x, y, width, height } = await grip.boundingBox()
      await page.mouse.move(x + width / 2, y + height / 2)
      await page.mouse.down()
      await page.mouse.move(x + width / 2, y + height / 2 + delta, { steps: 6 })
    }
    await begin(-150)
    await page.mouse.up()
    assert.equal(await height(), before + 150)
    await grip.press('ArrowUp')
    assert.equal(await height(), before + 160)
    await begin(50)
    await page.keyboard.press('Escape')
    await page.mouse.up()
    assert.equal(await height(), before + 160)
    await el('.panel-toggle').click()
    await el('.run-panel').waitFor({ state: 'hidden' })
    await el('.panel-toggle').click()
    await grip.waitFor()
    assert.equal(await height(), before + 160)
    console.log('PASS monitor resize, keyboard, cancel and restored height')
    const plot = el('.spark')
    const steps = plot.locator('.steps')
    const svg = plot.locator(':scope > svg')
    await steps.getByText('步 1', { exact: true }).waitFor()
    assert.deepEqual(await steps.locator('span').allTextContents(), ['步 1', '2600'])
    assert.equal(await plot.locator('.range span').first().textContent(), '9.000')
    assert.ok(pages.length >= 2)
    for (const q of pages)
      for (const [key, value] of Object.entries(spec.curve)) assert.equal(q.get(key), String(value))
    const burst = await svg.evaluate(async (plot) => {
      const original = plot.getBoundingClientRect
      const box = plot.getBoundingClientRect()
      let reads = 0
      plot.getBoundingClientRect = () => {
        reads++
        return original.call(plot)
      }
      try {
        const init = { bubbles: true, cancelable: true, clientX: box.x + box.width / 2 }
        for (let i = 0; i < 4; i++) {
          plot.dispatchEvent(new WheelEvent('wheel', { ...init, deltaY: -100 }))
          await Promise.resolve()
        }
        await new Promise(requestAnimationFrame)
        const wheel = reads
        reads = 0
        for (let i = 0; i < 8; i++)
          plot.dispatchEvent(new PointerEvent('pointermove', { ...init, clientX: box.x + i }))
        await new Promise(requestAnimationFrame)
        const move = reads
        plot.dispatchEvent(new PointerEvent('pointermove', init))
        plot.dispatchEvent(new PointerEvent('pointerleave'))
        await new Promise(requestAnimationFrame)
        return { wheel, move }
      } finally {
        delete plot.getBoundingClientRect
      }
    })
    assert.deepEqual(burst, { wheel: 1, move: 1 })
    const [left, right] = (await steps.locator('span').allTextContents()).map((t) =>
      Number(t.replace('步 ', '')),
    )
    assert.equal(
      right - left,
      [1, 2, 3, 4].reduce((length) => Math.round(length * 0.75), 2599),
    )
    assert.equal(await plot.locator('.readout').count(), 0)
    await btn('显示全部记录').click()
    await svg.scrollIntoViewIfNeeded()
    const rect = await svg.boundingBox()
    await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height / 2)
    // The pointer reads from the original series even when fewer points are drawn.
    const assessment = await el('.evaluation').innerText()
    assert.match(assessment, /第 2400 步/)
    assert.doesNotMatch(assessment, /张|本次最低|累计验证/)
    const readout = plot.locator('.value')
    const hovered = (await readout.innerText()).match(/^步 (\d+) · (\S+)$/)
    assert.ok(hovered)
    const step = Number(hovered[1])
    assert.ok(Math.abs(step - 1300) < 10)
    assert.equal(hovered[2], ((step % 17) / 20).toPrecision(6))
    for (const fraction of [0.04, 0.29, 0.7, 0.98]) {
      const at = rect.x + rect.width * fraction
      await page.mouse.move(at, rect.y + rect.height / 2)
      await page.evaluate(() => new Promise(requestAnimationFrame))
      const tooltip = await readout.boundingBox()
      assert.ok(tooltip.x >= rect.x - 1 && tooltip.x + tooltip.width <= rect.x + rect.width + 1)
      assert.ok(Math.min(Math.abs(tooltip.x - at), Math.abs(tooltip.x + tooltip.width - at)) <= 20)
    }
    await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height / 2)
    await page.mouse.wheel(0, -160)
    await el('.spark.zoomed').waitFor()
    const middle = await steps.innerText()
    await page.mouse.down()
    await page.mouse.move(rect.x + rect.width * 0.7, rect.y + rect.height / 2, { steps: 6 })
    await page.mouse.up()
    assert.notEqual(await steps.innerText(), middle)
    await page.mouse.down()
    await page.evaluate(() => window.dispatchEvent(new Event('blur')))
    await page.mouse.up()
    assert.equal(await el('.spark.panning').count(), 0)
    await btn('跟随最新记录').click()
    assert.equal(await steps.locator('span').last().textContent(), '2600')
    await page.getByLabel('平移曲线').press('Home')
    assert.equal(await steps.locator('span').first().textContent(), '步 1')
    await btn('显示全部记录').click()
    const select = page.getByLabel('曲线指标')
    assert.ok(
      await select.evaluate(
        (s) => !CSS.supports('appearance:base-select') || getComputedStyle(s).appearance === 'base-select',
      ),
    )
    // Zoom to a short series and ensure its gradient is local to this chart.
    for (let i = 0; i < 6; i++) await btn('放大横坐标').click()
    assert.equal(await svg.locator('path.trend').count(), 1)
    const fillId = await svg.locator('linearGradient').getAttribute('id')
    assert.ok(fillId)
    assert.equal(await svg.locator('path[fill^="url"]').getAttribute('fill'), 'url(#' + fillId + ')')
    await select.selectOption('lr')
    assert.equal(await svg.locator('path.trend').count(), 0)
    const ticks = plot.locator('.range span')
    assert.equal(new Set(await ticks.allTextContents()).size, 5)
    assert.ok(await ticks.evaluateAll((nodes) => nodes.every((el) => el.scrollWidth <= el.clientWidth + 1)))
    await select.selectOption('validation_loss')
    assert.equal(await svg.locator('circle').count(), 2)
    assert.equal(await svg.locator('linearGradient').count(), 0)
    assert.deepEqual(await steps.locator('span').allTextContents(), ['步 200', '2400'])
    await btn('放大横坐标').click()
    await el('.empty-window').waitFor()
    await svg.dblclick()
    assert.deepEqual(await steps.locator('span').allTextContents(), ['步 200', '2400'])
    await grip.press('End')
    assert.equal(await height(), Number(await grip.getAttribute('aria-valuemax')))
    await grip.press('Home')
    assert.equal(await height(), before)
    await grip.press('Shift+ArrowUp')
    assert.equal(await height(), before + 1)
    await grip.dblclick()
    assert.equal(await height(), before)
    // Exercise two keys in one frame, before ResizeObserver can update the grip.
    const quick = await grip.evaluate(async (el) => {
      function press(key) {
        el.dispatchEvent(
          new KeyboardEvent('keydown', { key, shiftKey: true, bubbles: true, cancelable: true }),
        )
      }
      press('End')
      await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))
      press('Home')
      await Promise.resolve()
      const reset = Number(el.getAttribute('aria-valuenow'))
      press('ArrowUp')
      await Promise.resolve()
      return [reset, el.parentElement.offsetHeight, Number(el.getAttribute('aria-valuenow'))]
    })
    assert.deepEqual(quick, [before, before + 1, before + 1])
    await grip.press('Home')
    console.log(
      'PASS 2600 updates, older peaks, zoom, pan, follow, sparse validation, fit and double-click reset',
    )
    await btn('日志').click()
    const lines = el('.log-line small')
    await btn('前 120 条').click()
    await btn('返回最新').waitFor()
    await lines
      .last()
      .filter({ hasText: /^2480$/ })
      .waitFor()
    await btn('前 120 条').click()
    await lines
      .last()
      .filter({ hasText: /^2360$/ })
      .waitFor()
    await btn('后 120 条').click()
    await lines
      .last()
      .filter({ hasText: /^2480$/ })
      .waitFor()
    assert.equal(await lines.first().innerText(), '2361')
    const release = Promise.withResolvers()
    const done = Promise.withResolvers()
    const history = '**/events?limit=120&before=*'
    await page.route(
      history,
      async (route) => {
        const response = await route.fetch()
        await release.promise
        await route.fulfill({ response })
        done.resolve()
      },
      { times: 1 },
    )
    try {
      const pending = page.waitForRequest(history)
      await btn('前 120 条').click()
      await pending
      await btn('返回最新').click()
      assert.equal(await lines.last().innerText(), '2600')
    } finally {
      release.resolve()
    }
    await done.promise
    await page.evaluate(
      () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
    )
    assert.equal(await lines.last().innerText(), '2600')
    assert.equal(await btn('返回最新').count(), 0)
    assert.ok(await btn('前 120 条').isEnabled())
    console.log('PASS returning to latest logs cancels a delayed older page')
    await el('.panel-toggle').click()
    await el('.flowname').click()
    await el('.workflow-picker .more-examples').click()
    await el('.file-menu').getByRole('button', { name: 'MOSS · 训练中采样', exact: true }).click()
    await node('sample').click()
    await btn('编辑采样提示词').click()
    const inspector = el('.inspector')
    const input = (name) => inspector.getByLabel(name, { exact: true })
    const change = async (name, value) => {
      await input(name).fill(String(value))
      await input(name).blur()
    }
    const [a, b] = spec.training_sinks.prompts
    const original = await input('图片 1 宽度').inputValue()
    await change('图片 1 宽度', 79)
    assert.equal(await input('图片 1 宽度').inputValue(), original)
    assert.match(await inspector.getByRole('alert').innerText(), /已保留原值/)
    await btn('预检并运行').click()
    await input('图片 1 宽度').and(el(':focus[aria-invalid="true"]')).waitFor()
    assert.equal(await input('图片 1 宽度').inputValue(), '79')
    assert.equal(await el('dialog.check').count(), 0)
    await input('图片 1 宽度').press('Escape')
    assert.equal(await input('图片 1 宽度').inputValue(), original)
    assert.equal(await inspector.getByRole('alert').count(), 0)
    await change('图片 1 宽度', a.width)
    await change('图片 1 高度', a.height)
    await change('采样提示词 1', a.prompt)
    await btn('添加提示词').click()
    await change('采样提示词 2', b.prompt)
    await btn('交换图片 2 宽高').click()
    await change('图片 2 高度', b.height)
    await btn('上移提示词 2').click()
    assert.equal(await input('采样提示词 1').inputValue(), b.prompt)
    await input('采样提示词 2').fill(a.prompt + '\nsecond line')
    await page.keyboard.press('Control+s')
    const form = el('dialog.entry-form')
    await form.getByLabel('名称', { exact: true }).fill('采样列表')
    const save = page.waitForResponse('**/api/v1/library/save')
    await form.getByRole('button', { name: '保存', exact: true }).click()
    const reply = await save
    assert.equal(reply.status(), 200)
    const flow = reply.request().postDataJSON().payload
    assert.deepEqual(flow.nodes.find((n) => n.kind === 'prompts').params['sample.prompts'], [
      b,
      { ...a, prompt: a.prompt + '\nsecond line' },
    ])
    await form.waitFor({ state: 'detached' })
    await page.reload()
    await el('.connection i.lit').waitFor()
    await node('prompts').click()
    assert.equal(await input('图片 1 高度').inputValue(), String(b.height))
    assert.equal(await input('采样提示词 2').inputValue(), a.prompt + '\nsecond line')
    await btn('移除提示词 1').click()
    assert.equal(await input('图片 1 宽度').inputValue(), String(a.width))
    assert.equal(await input('采样提示词 2').count(), 0)
    console.log(
      'PASS downstream prompt editor, invalid size, reordering, focused multi-line save and reload',
    )
    // Invalid cells must stay attached to their own image across edits
    // and reordering, even when the field is well below the viewport.
    const posted = []
    const record = (request) => {
      if (request.method() === 'POST' && /\/(checks|runs)$/.test(request.url())) posted.push(request.url())
    }
    page.on('request', record)
    for (let i = 2; i <= 8; i++) {
      await btn('添加提示词').click()
      await change('采样提示词 ' + i, 'image ' + i)
    }
    await change('图片 8 高度', 79)
    await change('图片 3 宽度', 77)
    await change('采样提示词 2', 'other image')
    const locateInvalid = async (name, value) => {
      await btn('预检并运行').click()
      const cell = input(name)
      await cell.and(el(':focus[aria-invalid="true"]')).waitFor()
      assert.equal(await cell.inputValue(), value)
      assert.ok(
        await cell.evaluate((field) => {
          const box = field.getBoundingClientRect()
          return document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2) === field
        }),
      )
      assert.deepEqual(posted, [])
    }
    assert.equal(await inspector.locator('[aria-invalid=true]').count(), 2)
    await locateInvalid('图片 8 高度', '79')
    await input('图片 8 高度').press('Escape')
    await btn('上移提示词 3').click()
    assert.equal(await input('采样提示词 2').inputValue(), 'image 3')
    await locateInvalid('图片 2 宽度', '77')
    await btn('移除提示词 1').click()
    await locateInvalid('图片 1 宽度', '77')
    await btn('移除提示词 1').click()
    assert.equal(await inspector.locator('[aria-invalid=true]').count(), 0)
    assert.equal(await inspector.getByRole('alert').count(), 0)
    page.off('request', record)
    console.log('PASS individual prompt size errors follow row edits, moves and removal and stay visible')
    await streamTest(page)
  },
  { home, showScrollbars: true },
)
