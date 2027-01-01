import assert from 'node:assert/strict'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { blank, link, newBlock } from '../src/flow/graph.ts'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
const samples = resolve(opts.home, 'wide-input')
await mkdir(samples)
opts.args.push('--data', samples)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const wide = await page.evaluate(() => {
    const c = document.createElement('canvas')
    c.width = 2000
    c.height = 1000
    const ctx = c.getContext('2d')
    ctx.fillStyle = '#2440cc'
    ctx.fillRect(0, 0, c.width, c.height)
    return c.toDataURL('image/png').split(',')[1]
  })
  await writeFile(resolve(samples, 'wide.png'), Buffer.from(wide, 'base64'))
  await writeFile(resolve(samples, 'wide.txt'), 'wide blue canvas')
  const data = (await api('/resources')).roots.find((r) => r.name === 'wide-input')
  assert.ok(data?.ref)
  const w = blank('尺寸设置与预览')
  w.nodes = [
    newBlock('subset', 0, 0, { 'data.directory': data.ref }, 'pairs'),
    newBlock('dataset', 300, 16, { 'data.resolution': 1024, 'data.buckets': true }, 'process'),
    newBlock('preview', 600, 0, {}, 'see'),
  ]
  w.edges = [link('pairs', 'process', 'subset'), link('process', 'see', 'data')]
  const click = (root, name) => root.getByRole('button', { name, exact: true }).click()
  const bySide = (root) => click(root, '按分辨率设置')
  const byMP = (root) => click(root, '按MP设置')
  const card = page.locator('.block.dataset')
  const inspector = page.locator('.inspector')
  const field = (k) => inspector.locator('[id="in-data.' + k + '"]')
  const side = field('resolution')
  const mp = field('megapixels')
  const inline = card.locator('input.size-input')
  const dialog = page.locator('dialog.check')
  const quick = page.locator('dialog.prepare')
  const primary = page.locator('.topbar .primary')
  const fit = async () => {
    await page.locator('.connection i.lit').waitFor()
    await page.locator('button[title="适应视图 (F)"]').click()
    await card.locator('header strong').click()
  }
  const save = async (key, value) =>
    page.waitForFunction(
      ([k, v]) => {
        const wf = JSON.parse(localStorage.getItem('lp.canvas.workflow.v1') || '{}')
        return wf.nodes?.find((n) => n.kind === 'dataset')?.params[k] === v
      },
      [key, value],
    )
  const valid = async () => {
    await dialog.locator('.check-tag.ready, .check-tag.failed').waitFor({ timeout: 90000 })
    assert.equal(await dialog.locator('.check-tag.failed').count(), 0, await dialog.innerText())
  }
  const preview = async (expected) => {
    await primary.click()
    await valid()
    assert.match(await dialog.locator('.preview-grid figure').first().innerText(), expected)
    await click(dialog, '返回画布')
  }
  await page.setViewportSize({ width: 1570, height: 872 })
  await page.evaluate((g) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(g)), w)
  await page.reload()
  await fit()
  assert.equal(await side.inputValue(), '1024')
  assert.equal(await mp.count(), 0)
  await byMP(card)
  assert.equal(await mp.inputValue(), '1.048576')
  assert.equal(await inline.inputValue(), '1.048576')
  assert.equal(await side.count(), 0)
  await inline.fill('1')
  await bySide(card) // change input and mode in one gesture
  assert.equal(await side.inputValue(), '992')
  await save('data.resolution', 992)
  await page.reload()
  await fit()
  await byMP(inspector)
  assert.equal(await mp.inputValue(), '1')
  await save('data.megapixels', 1)
  await page.reload()
  await fit()
  assert.equal(await mp.inputValue(), '1')
  for (const value of ['0', '-1', '4.194305', '0.0000001', '1.0000001', '']) {
    await mp.fill(value)
    await mp.blur()
    assert.equal(await mp.inputValue(), '1', value)
  }
  await preview(/1408 × 704/)
  await bySide(inspector)
  await preview(/1392 × 688/)
  await side.fill('768')
  await byMP(inspector)
  assert.equal(await mp.inputValue(), '0.589824')
  await page.keyboard.press('Control+z')
  assert.equal(await side.inputValue(), '768')
  await page.keyboard.press('Control+y')
  assert.equal(await mp.inputValue(), '0.589824')
  await mp.fill('1')
  await bySide(inspector)
  assert.match(await inspector.locator('.mp-limit').innerText(), /切回 MP 恢复 1/)
  await click(inspector, '分辨率 转为输入')
  const valueNode = page.locator('.block.value')
  await valueNode.waitFor()
  assert.equal(await side.inputValue(), '992')
  // Both cards edit the same value node. No second size belongs to the host.
  assert.equal(await inline.inputValue(), '992')
  assert.match(await inline.getAttribute('aria-label'), /编辑来源/)
  await byMP(inspector)
  assert.equal(await mp.inputValue(), '1')
  assert.equal(await inline.inputValue(), '1')
  await inline.fill('0.524288')
  await inline.blur()
  assert.equal(await valueNode.locator('input.size-input').inputValue(), '0.524288')
  await valueNode.locator('header strong').click()
  assert.equal(await mp.inputValue(), '0.524288')
  await preview(/1024 × 512/)
  assert.equal((await api('/runs')).total, 0)
  console.log('PASS MP card, persistence, undo, active input, validation, preview and shared parameters')

  // Keep the MP value intact when an older service is reused. Never translate
  // its budget or post an unknown field. A manual switch still works.
  await page.route('**/api/v1/catalog?*', async (route) => {
    const response = await route.fetch()
    const body = await response.json()
    delete body.fields['data.megapixels']
    await route.fulfill({ response, json: body })
  })
  let posts = 0
  page.on('request', (req) => {
    if (req.method() === 'POST' && req.url().endsWith('/checks')) posts++
  })
  await page.waitForFunction(() =>
    JSON.parse(localStorage.getItem('lp.canvas.workflow.v1') || '{}').nodes?.some(
      (n) => n.kind === 'value' && n.params['data.megapixels'] === 0.524288,
    ),
  )
  await page.reload()
  await fit()
  await valueNode.locator('header strong').click()
  assert.equal(await mp.inputValue(), '0.524288')
  assert.match(await inspector.locator('.mp-limit').innerText(), /不支持 MP/)
  await primary.click()
  await dialog.locator('.check-tag.failed').waitFor()
  assert.match(await dialog.innerText(), /切回分辨率/)
  assert.equal(posts, 0)
  await click(dialog, '返回画布')
  await bySide(inspector)
  await preview(/1008 × 496/)
  assert.equal(posts, 1)
  await page.unroute('**/api/v1/catalog?*')
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  console.log('PASS older service preserves MP, blocks accidental changes, accepts manual resolution')

  // The 2:1 image yields 96 x 48 at 5123 pixels. Rounding first to a
  // reference side of 64 would train at 80 x 32 instead.
  const native = opts.native
    .replace('resolution = 64', 'megapixels = 0.004096')
    .replace('directory = "data"', 'directory = ' + JSON.stringify(samples.replaceAll('\\', '/')))
  await loadNative(page, native)
  await click(page, '训练准备')
  const size = quick.locator('[data-setting="data.megapixels"] input')
  assert.equal(await size.inputValue(), '0.004096')
  await bySide(quick)
  assert.equal(await quick.getByLabel('分辨率', { exact: true }).inputValue(), '64')
  await byMP(quick)
  await size.fill('4.194305')
  assert.ok(await quick.getByRole('button', { name: '开始预检' }).isDisabled())
  await size.press('Escape')
  assert.equal(await size.inputValue(), '0.004096')
  await size.fill('0.005123')
  await click(quick, '开始预检')
  await valid()
  assert.match(await dialog.locator('.submit-summary').innerText(), /像素上限 0\.005123 MP/)
  assert.match(await dialog.locator('.submit-summary').innerText(), /训练尺寸 96 × 48/)
  const buckets = dialog.locator('.shape-stats > summary')
  assert.match(await buckets.innerText(), /^1 个分桶\s*·\s*每轮使用 1 份/)
  await buckets.click()
  const rows = dialog.getByRole('table', { name: '每轮分桶用量' }).locator('tbody tr')
  assert.equal(await rows.count(), 1)
  assert.match(await rows.getByRole('rowheader').innerText(), /96 × 48/)
  assert.deepEqual(await rows.getByRole('cell').allTextContents(), ['1', '1', '0', '1'])
  await click(dialog, '生效参数')
  const search = dialog.getByLabel('筛选生效参数')
  await search.fill('data.megapixels')
  assert.match(await dialog.locator('.source-row').innerText(), /0\.005123/)
  await search.fill('data.resolution')
  assert.equal(await dialog.locator('.source-row').count(), 0)
  await click(dialog, '原生 TOML')
  const submitted = await dialog.locator('pre').innerText()
  assert.match(submitted, /megapixels = 0\.005123/)
  assert.doesNotMatch(submitted, /resolution = /)
  await click(dialog, '排队运行')
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snap = await api('/runs/' + id + '/snapshot')
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8'))
  assert.equal(snap.native.trim(), submitted.trim())
  const params = snap.flow.nodes.find((n) => n.kind === 'dataset').params
  assert.equal(params['data.megapixels'], 0.005123)
  assert.ok(!('data.resolution' in params))
  assert.equal(snap.config.data.megapixels, 0.005123)
  assert.ok(!('resolution' in snap.config.data))
  assert.deepEqual(actual.config.data, snap.config.data)
  assert.equal(actual.config.runtime.device, 'cpu')
  const manifest = JSON.parse(await readFile(resolve(row.directory, 'inputs.json'), 'utf8'))
  assert.deepEqual(
    manifest.samples.map((s) => s.size),
    [[2000, 1000]],
  )
  assert.deepEqual(
    manifest.samples.map((s) => s.bucket),
    [[96, 48]],
  )
  assert.equal(row.result.integrity, 'verified')
  console.log('PASS prepared MP, TOML, snapshot, 96x48 manifest, resolved CPU worker and output', id)
}, opts)
