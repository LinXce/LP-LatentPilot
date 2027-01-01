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
    return dict(**plan, step=i, epoch=(i+99)//100, lr=0.001, grad_norm=2,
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
        window.sendUpdate = (data) =>
          this.onmessage(new MessageEvent('message', { data: JSON.stringify(data) }))
      }
      close() {}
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
    const rect = await svg.boundingBox()
    await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height / 2)
    await page.mouse.wheel(0, -160)
    await el('.spark.zoomed').waitFor()
    const middle = await steps.innerText()
    await page.mouse.down()
    await page.mouse.move(rect.x + rect.width * 0.7, rect.y + rect.height / 2, { steps: 6 })
    await page.mouse.up()
    assert.notEqual(await steps.innerText(), middle)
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
    await select.selectOption('validation_loss')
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
    console.log(
      'PASS 2600 updates, older peaks, zoom, pan, follow, sparse validation, fit and double-click reset',
    )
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
    await streamTest(page)
  },
  { home, showScrollbars: true },
)
