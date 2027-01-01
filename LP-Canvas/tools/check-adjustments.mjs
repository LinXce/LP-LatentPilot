import { execFileSync } from 'node:child_process'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
import { fixture, http, waitUntil, loadNative } from './flows.mjs'

const opts = await fixture()
const folder = resolve(opts.home, 'edit-source')
execFileSync(
  process.env.LP_PYTHON,
  [
    '-I',
    '-B',
    '-c',
    `
from pathlib import Path
from PIL import Image
import sys
root=Path(sys.argv[1])
(root/'mask').mkdir(parents=True)
region=Image.new("L",(128,64),0)
region.paste(255,(64,0,96,64))
region.save(root/'mask/0.png')
for i,k in enumerate(["a","b","c"]):
    p=root/k
    p.mkdir(parents=True)
    for j in range(2):
        im=Image.new("RGB",(128,64),(i,10+j,200))
        im.paste("red",(64,0,128,64))
        im.save(p/f"{j}.png")
        (p/f"{j}.txt").write_text("blue, green",encoding="utf8")
`,
    folder,
  ],
  { windowsHide: true },
)
opts.args.push('--data', folder)
await withPage(async (page, server) => {
  const { api, work } = await http(server)
  const click = (label, root = page) => root.getByRole('button', { name: label, exact: true }).click()
  const root = (await api('/resources')).roots.find((v) => v.role === 'data' && v.path === folder)
  assert.ok(root)
  const bound = root.ref + '/a'
  const initial = await api('/library/save', {
    kind: 'dataset',
    name: '非破坏性调整',
    payload: { 'data.directory': bound, 'data.mask_directory': root.ref + '/mask' },
  })
  await click('数据集管理')
  const detail = page.locator('.shelf-detail')
  const form = page.locator('.entry-form')
  await click('编辑', detail)
  const mask = form.locator('.preset-options').filter({ hasText: '独立蒙版' })
  await mask.locator('summary').click()
  await mask.getByText('已绑定').waitFor()
  await mask.locator('summary').click()
  await form.locator('.adjust-open').click()
  const dialog = page.locator('.adjustment-window')
  await click('1.png', dialog)
  await dialog.getByLabel('排除此图').check()
  await click('0.png', dialog)
  await dialog.locator('summary').filter({ hasText: '预览设置' }).click()
  await dialog.getByLabel('按比例分桶').uncheck()
  const slider = dialog.locator('.recipe-slider input')
  await slider.press('End')
  await dialog.getByLabel('匹配标签').fill('red')
  await click('添加标签规则', dialog)
  await dialog.getByText('blue, green, red', { exact: true }).waitFor()
  await dialog.locator('.crop-preview img').waitFor()
  assert.equal(
    await dialog.locator('.gallery-tile.selected img').evaluate((im) => getComputedStyle(im).filter),
    'none',
  )
  assert.match(
    await dialog.locator('.gallery-tile.excluded img').evaluate((im) => getComputedStyle(im).filter),
    /grayscale/,
  )
  await page.screenshot({ path: 'local/adjustments.png' })
  await click('应用到草稿', dialog)
  await click('保存', form)
  await form.waitFor({ state: 'hidden' })
  const saved = await api('/library/' + initial.id)
  assert.equal(saved.payload['data.mask_directory'], root.ref + '/mask')
  assert.equal(saved.revision, 2)
  const edits = saved.payload['data.edits']
  assert.equal(edits.length, 3)
  assert.equal(edits.find((v) => v.image === '1.png').exclude, true)
  assert.equal(edits.find((v) => v.image === '0.png').x, 1)
  await click('编辑', detail)
  await form.locator('.dataset-versions summary').click()
  await click('载入此版本', form)
  await click('保存', form)
  await form.waitFor({ state: 'hidden' })
  const restored = await api('/library/' + initial.id)
  assert.equal(restored.revision, 3)
  assert.ok(!restored.payload['data.edits'])
  assert.deepEqual(
    (await api('/library/' + initial.id + '/dataset-versions?revision=2')).payload['data.edits'],
    edits,
  )
  await click('训练画布')
  const source = folder.replaceAll('\\', '/')
  const native = opts.native
    .replace(
      'directory = "data"',
      `
buckets=false
subsets=[
 {directory="${source}/a", mask_directory="${source}/mask",mask_floor=0.1,sampling_share=60, edits=[{image="1.png",exclude=true},{image="0.png",x=1.0},{action="add",tag="red"}]},
 {directory="${source}/b", sampling_share=25, regularization="class"},
 {directory="${source}/c", sampling_share=15, regularization="preserve"}
]`,
    )
    .replace('max_steps = 4', 'max_epochs = 1')
    .replace('save_every = 2', 'save_every = 0')
  const body = await work(native)
  const view = await api('/checks/' + body.check_id)
  assert.deepEqual(view.dataset.examples_per_subset, [12, 5, 3])
  assert.deepEqual(view.dataset.regularization_examples, { class: 5, preserve: 3 })
  assert.equal(view.dataset.masked_items, 1)
  assert.equal(view.plan.total_steps, 10)
  await loadNative(page, native)
  const mode = page.locator('.mixture-mode').first()
  await mode.waitFor()
  await mode.getByText('重复', { exact: true }).click()
  await mode.getByText('配比', { exact: true }).click()
  await page.waitForTimeout(580)
  const w = await page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  const subscribed = w.nodes.filter((v) => v.kind === 'subset')
  assert.deepEqual(
    subscribed.map((v) => v.params['data.sampling_share']),
    [60, 25, 15],
  )
  assert.deepEqual(subscribed[0].params['data.edits'], edits)
  const check = await api('/checks', { flow: w, target: w.target })
  await waitUntil(async () => {
    const r = await api('/checks/' + check.id)
    if (r.state === 'checking') return false
    assert.equal(r.state, 'ready', r.reason)
    return true
  })
  const job = await api('/runs', { ...body, flow: w, target: w.target, check_id: check.id })
  const done = await waitUntil(async () => {
    const r = await api('/runs/' + job.id)
    return ['succeeded', 'failed', 'interrupted'].includes(r.status) && r
  })
  assert.equal(done.status, 'succeeded', done.error)
  assert.equal(done.progress.step, 10)
  const actual = JSON.parse(await readFile(resolve(done.directory, 'inputs.json'), 'utf8')).samples
  assert.equal(actual.length, 5)
  assert.equal(actual[0].prompt, 'blue, green, red')
  assert.deepEqual(actual[0].crop, [64, 0, 128, 64])
  assert.ok(actual[0].mask && actual[0].external_mask.digest)
  assert.equal(actual[0].mask_floor, 0.1)
  assert.equal(actual.at(-1).regularization, 'preserve')
  assert.equal(await readFile(resolve(folder, 'a/0.txt'), 'utf8'), 'blue, green')
  assert.deepEqual(
    ['a', 'b', 'c'].map((k) =>
      actual.filter((s) => s.directory.endsWith(k)).reduce((n, s) => n + s.repeats, 0),
    ),
    [12, 5, 3],
  )
  console.log(
    'PASS gallery crop, tag, history, mask and 60/25/15 instance/class/preservation through one CPU epoch',
  )
}, opts)
