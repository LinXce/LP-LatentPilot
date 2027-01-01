import { withPage } from './with-engine.mjs'
import { fixture, http, waitUntil } from './flows.mjs'
import assert from 'node:assert/strict'
import { cp, readFile, writeFile } from 'node:fs/promises'
import { execFileSync } from 'node:child_process'
import { resolve } from 'node:path'

const opts = await fixture()
const isolated = resolve(opts.home, '独立 测试')
await cp(resolve(process.env.LP_FIXTURE, 'data'), isolated, { recursive: true })
opts.native =
  opts.native.replace('directory = "data"', 'directory = "' + isolated.replaceAll('\\', '/') + '"') +
  '\n[sample]\nprompts = ["red blue"]\nnegative_prompt = "red red"\nwidth = 64\nheight = 64\nsteps = 6\nskip_layer = -1\nevery_steps = 2\nat_end = true\n'
opts.args.push('--data', isolated)
console.log('branches', opts.home)
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const tiny = (await work(opts.native)).flow
  const saved = () => page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  const choose = async (label) => {
    await page.locator('.flowname').click()
    await page.locator('.workflow-picker .more-examples').click()
    await page.locator('.file-menu').getByText(label, { exact: true }).click()
    await page.waitForTimeout(470)
    return saved()
  }
  const graph = await choose('LoRA 与 LoKr 对照')
  assert.equal(graph.nodes.length, 17)
  assert.ok(
    graph.edges.some((e) => e.source === 'prompts' && e.target === 'sample' && e.port === 'prompts'),
  )
  assert.deepEqual(
    graph.edges.filter((e) => e.port === 'sample').map((e) => e.source),
    ['train-a', 'train-b'],
  )
  await page.screenshot({ path: 'local/compare.png' })
  await page.locator('[data-node=subset] header strong').click()
  await click('只给此分支复制')
  await page.waitForTimeout(500)
  const fork = await saved()
  const dataOf = (id) => fork.edges.find((e) => e.port === 'data' && e.target === id).source
  assert.equal(fork.nodes.length, 19)
  assert.equal(dataOf('train-b'), 'dataset')
  assert.notEqual(dataOf('train-a'), 'dataset')
  await page.keyboard.press('Control+z')
  const w = await choose('从已有保存点继续')
  const req = await api('/checks', { flow: w, target: w.target })
  const missing = await waitUntil(async () => {
    const v = await api('/checks/' + req.id)
    return v.state !== 'checking' && v
  })
  assert.equal(missing.error.field, 'resume.state')
  for (const n of graph.nodes) {
    const original = tiny.nodes.find((b) => b.kind === n.kind)
    if (!original) continue
    const savedName = n.params['output.name']
    n.params =
      n.id === 'adapter-b'
        ? { 'components.adapter': 'lokr', 'lokr.rank': 4, 'lokr.alpha': 0 }
        : original.params
    if (savedName) n.params = { ...n.params, 'output.name': savedName }
  }
  graph.nodes.push({ ...tiny.nodes.find((n) => n.kind === 'runtime'), x: 0, y: 660 })
  for (const target of ['train-a', 'train-b'])
    graph.edges.push({ source: 'runtime', target, out: 'runtime', port: 'runtime' })
  await page
    .locator('input[type=file]')
    .first()
    .setInputFiles({
      name: 'branches.lpflow.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(graph)),
    })
  await page.locator('.choose-target').waitFor()
  const originals = []
  const runs = []
  async function queue(key, label) {
    await page.locator('.choose-target').selectOption(key)
    await page.locator('.topbar .primary').click()
    await page
      .locator('.check button.primary')
      .filter({ hasText: '排队运行 ' + label })
      .click({ timeout: 20000 })
    await page.waitForFunction((ids) => {
      const id = document.querySelector('.run-body')?.dataset.current
      return id && !ids.includes(id)
    }, runs)
    const id = await page.locator('.run-body').getAttribute('data-current')
    runs.push(id)
    originals.push(await api('/runs/' + id + '/snapshot'))
    await page.locator('.panel-toggle').click()
  }
  await queue('train-a', 'A · LoRA')
  await queue('train-b', 'B · LoKr')
  const result = []
  async function check(id) {
    const done = await waitUntil(async () => {
      const r = await api('/runs/' + id)
      return ['failed', 'succeeded', 'interrupted'].includes(r.status) && r
    })
    assert.equal(done.status, 'succeeded', done.error)
    assert.ok(done.result.exports.length > 0)
    const ev = (await readFile(resolve(done.directory, 'events.jsonl'), 'utf8'))
      .trim()
      .split(/\r?\n/)
      .map((t) => JSON.parse(t))
    const stages = ev.filter((e) => e.event === 'stage' && 'shared_hits' in e)
    const detail = stages.map((e) => [e.items, e.hits, e.shared_hits])
    console.log(id, done.adapter, JSON.stringify(detail))
    assert.equal(detail.length, 2)
    result.push(detail)
    return done
  }
  const a = await check(runs[0]),
    b = await check(runs[1])
  assert.equal(a.adapter, 'lora')
  assert.equal(b.adapter, 'lokr')
  assert.notEqual(a.directory, b.directory)
  assert.equal(a.progress.step, 4)
  assert.equal(b.progress.step, 4)
  assert.equal(originals[0].flow.id, originals[1].flow.id)
  assert.equal(originals[0].input_digest, originals[1].input_digest)
  assert.equal(result[1][0][2], 3)
  assert.ok(result[1][1][2] >= 4)
  async function change(native) {
    const req = await work(native)
    const { id } = await api('/runs', req)
    runs.push(id)
    await check(id)
  }
  if (!process.env.LP_SKIP_CACHE_VARIATIONS) {
    await change(opts.native.replace('[training]', '[training]\nlearning_rate = 0.0003'))
    assert.deepEqual(result[2], result[1])
    const png = resolve(isolated, '0.png')
    execFileSync(
      process.env.LP_PYTHON,
      [
        '-I',
        '-c',
        "import sys;from PIL import Image;im=Image.open(sys.argv[1]).convert('RGB');im.putpixel((2,2),(123,46,255));im.save(sys.argv[1])",
        png,
      ],
      { windowsHide: true },
    )
    await change(opts.native)
    assert.equal(result[3][0][2], 2)
    assert.deepEqual(result[3][1], result[1][1])
    await writeFile(resolve(isolated, '1.txt'), 'blue blue red')
    await change(opts.native)
    assert.equal(result[4][0][2], 3)
    assert.equal(result[4][1][2], result[1][1][2] - 1)
    await change(opts.native.replace('red blue', 'red blue blue'))
    assert.equal(result[5][0][2], 3)
    assert.equal(result[5][1][2], result[1][1][2] - 1)
    await page.locator('.panel-toggle').click()
    await page.locator('[title="刷新任务"]').click()
    await page.locator('[data-run="' + runs.at(-1) + '"]').click()
    await page.locator('.run-body[data-current="' + runs.at(-1) + '"]').waitFor()
    await click('样图')
    await page.locator('.thumbs button').first().click()
    await page.getByLabel('对比任务').selectOption(a.id)
    await page.getByText(/条件有差异.*提示词/).waitFor()
  }
  for (let i = 0; i < 2; i++) assert.deepEqual(await api('/runs/' + runs[i] + '/snapshot'), originals[i])
  console.log(
    'PASS branch choice, ordered isolation, shared data, immutable snapshots and targeted encodings',
  )
}, opts)
