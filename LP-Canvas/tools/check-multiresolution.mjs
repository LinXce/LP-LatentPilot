import assert from 'node:assert/strict'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { blank, link, newBlock } from '../src/flow/graph.ts'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
const samples = resolve(opts.home, 'multi-input')
await mkdir(samples)
opts.args.push('--data', samples)
await withPage(async (page, server) => {
  const { api } = await http(server)
  for (const [name, width, height] of [
    ['wide', 2000, 1000],
    ['small', 64, 64],
  ]) {
    const png = await page.evaluate(
      ([w, h]) => {
        const c = document.createElement('canvas')
        c.width = w
        c.height = h
        const ctx = c.getContext('2d')
        ctx.fillStyle = '#3562d4'
        ctx.fillRect(0, 0, w, h)
        ctx.fillStyle = '#ffbf1f'
        ctx.fillRect(0, 0, w / 4, h)
        return c.toDataURL('image/png').split(',')[1]
      },
      [width, height],
    )
    await writeFile(resolve(samples, name + '.png'), Buffer.from(png, 'base64'))
    await writeFile(resolve(samples, name + '.txt'), 'blue')
  }
  const data = (await api('/resources')).roots.find((r) => r.name === 'multi-input')
  const w = blank('多分辨率与分桶')
  w.target = 'see'
  w.nodes = [
    newBlock('subset', 0, 0, { 'data.directory': data.ref }, 'pairs'),
    newBlock('dataset', 300, 0, { 'data.megapixels': 1, 'data.buckets': true }, 'process'),
    newBlock('preview', 600, 0, {}, 'see'),
  ]
  w.edges = [link('pairs', 'process', 'subset'), link('process', 'see', 'data')]
  const card = page.locator('.block.dataset')
  const inspector = page.locator('.inspector')
  const mode = (root, key) => root.locator('.size-mode button[value="data.' + key + '"]').click()
  const input = (key) => inspector.locator('[id="in-data.' + key + '"]')
  const inline = card.locator('input.size-input')
  const dialog = page.locator('dialog.check')
  const click = (root, name) => root.getByRole('button', { name, exact: true }).click()
  const valid = async () => {
    await dialog.locator('.check-tag.ready,.check-tag.failed').waitFor({ timeout: 90000 })
    assert.equal(await dialog.locator('.check-tag.failed').count(), 0, await dialog.innerText())
  }
  const fit = async () => {
    await page.locator('.connection i.lit').waitFor()
    await page.keyboard.press('f')
    await card.locator('header strong').click()
  }
  const verify = async (root) => {
    const clipped = await root.evaluate((el) =>
      [...el.querySelectorAll('.size-mode button, .size-input, .size-options button')]
        .filter((control) => control.scrollWidth > control.clientWidth + 2)
        .map((el) => el.textContent || el.value),
    )
    assert.deepEqual(clipped, [])
  }
  await page.setViewportSize({ width: 1570, height: 872 })
  await page.evaluate((doc) => {
    localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(doc))
    localStorage.setItem('lp.canvas.design', 'classic')
    localStorage.setItem('lp.canvas.theme', 'light')
  }, w)
  await page.reload()
  await fit()
  await mode(card, 'resolutions')
  assert.equal(await inline.inputValue(), '512 768 1024')
  assert.equal(await input('resolutions').inputValue(), '512 768 1024')
  await inline.fill('1024，512 768, 512')
  await inline.press('Enter')
  assert.equal(await inline.inputValue(), '512 768 1024')
  await input('resolutions').fill('511, 512')
  await input('resolutions').press('Enter')
  assert.match(await inspector.locator('.field-rejection').innerText(), /16/)
  await input('resolutions').press('Escape')
  await click(inspector, '768')
  assert.equal(await inline.inputValue(), '512 1024')
  await click(inspector, '768')
  await mode(inspector, 'megapixels')
  assert.equal(await inline.inputValue(), '1')
  await mode(inspector, 'resolutions')
  await click(inspector, '64')
  assert.equal(await input('bucket_step').inputValue(), '64')
  await input('buckets').click()
  assert.equal(await input('bucket_step').count(), 0)
  await input('buckets').click()
  assert.equal(await input('bucket_step').inputValue(), '64')
  await verify(card)
  await verify(inspector)
  await card.screenshot({ path: resolve(opts.home, 'card.png') })
  await inspector.screenshot({ path: resolve(opts.home, 'choices.png') })
  await page.locator('.block.subset header strong').click()
  await inspector.locator('.adjust-open').click()
  const gallery = page.locator('.adjustment-window')
  await click(gallery, 'wide.png')
  await gallery.getByText('分桶 1408 × 704', { exact: true }).waitFor()
  assert.equal(await gallery.locator('.crop-sizes button').count(), 3)
  await click(gallery, '704 × 320')
  await gallery.getByText('分桶 704 × 320', { exact: true }).waitFor()
  const previewImage = gallery.locator('.crop-preview img')
  await previewImage.waitFor()
  const bounds = await previewImage.boundingBox()
  assert.ok(Math.abs(bounds.width / bounds.height - 2.2) < 0.01)
  await click(gallery, 'small.png')
  await gallery.getByText('分桶 64 × 64', { exact: true }).waitFor()
  assert.equal(await gallery.locator('.crop-sizes button').count(), 0)
  await page.keyboard.press('Escape')
  await gallery.waitFor({ state: 'hidden' })
  await card.locator('header strong').click()
  await page.locator('.topbar .primary').click()
  await valid()
  assert.match(await dialog.locator('.scale-summary').innerText(), /2 张训练图共生成 4 份/)
  assert.match(await dialog.locator('.scale-summary').innerText(), /合并 2 份/)
  for (const size of ['1408 × 704', '1024 × 512', '704 × 320', '64 × 64'])
    assert.ok((await dialog.innerText()).includes(size), size)
  await click(dialog, '返回画布')
  await input('buckets').click()
  await page.locator('.topbar .primary').click()
  await valid()
  for (const size of ['992 × 992', '768 × 768', '512 × 512'])
    assert.ok((await dialog.innerText()).includes(size), size)
  await click(dialog, '返回画布')
  await page.waitForFunction(
    () =>
      JSON.parse(localStorage.getItem('lp.canvas.workflow.v1') || '{}').nodes?.find(
        (n) => n.kind === 'dataset',
      )?.params['data.buckets'] === false,
  )
  await page.evaluate(() => {
    localStorage.setItem('lp.canvas.language', 'en')
    localStorage.setItem('lp.canvas.design', 'minimal')
    localStorage.setItem('lp.canvas.theme', 'dark')
  })
  await page.setViewportSize({ width: 1240, height: 810 })
  await page.reload()
  await fit()
  assert.equal(await inline.inputValue(), '512 768 1024')
  await input('buckets').click()
  assert.equal(await input('bucket_step').inputValue(), '64')
  await verify(card)
  await verify(inspector)
  await card.screenshot({ path: resolve(opts.home, 'card-dark.png') })
  await inspector.screenshot({ path: resolve(opts.home, 'choices-dark.png') })
  console.log(
    'PASS inline sizes, inspector shortcuts, mode restore, custom buckets, square crops, both themes',
    opts.home,
  )
  await page.evaluate(() => localStorage.setItem('lp.canvas.language', 'zh'))
  await page.waitForFunction(
    () =>
      JSON.parse(localStorage.getItem('lp.canvas.workflow.v1') || '{}').nodes?.find(
        (n) => n.kind === 'dataset',
      )?.params['data.bucket_step'] === 64,
  )
  await page.route('**/api/v1/catalog?*', async (route) => {
    const response = await route.fetch()
    const body = await response.json()
    delete body.fields['data.resolutions']
    delete body.fields['data.bucket_step']
    await route.fulfill({ response, json: body })
  })
  let checks = 0
  page.on('request', (req) => {
    if (req.method() === 'POST' && req.url().endsWith('/checks')) checks++
  })
  await page.reload()
  await fit()
  assert.equal(await inline.inputValue(), '512 768 1024')
  for (const message of ['不支持多分辨率', '不支持自定义分桶步长']) {
    await page.locator('.topbar .primary').click()
    await dialog.locator('.check-tag.failed').waitFor()
    assert.ok((await dialog.innerText()).includes(message), await dialog.innerText())
    await click(dialog, '返回画布')
    if (!message.includes('步长')) await mode(inspector, 'resolution')
  }
  assert.equal(checks, 0)
  await inspector.locator('.size-options button').filter({ hasText: '自动' }).click()
  await page.locator('.topbar .primary').click()
  await valid()
  assert.equal(checks, 1)
  await click(dialog, '返回画布')
  await page.unroute('**/api/v1/catalog?*')
  console.log('PASS older v1 service blocks unsupported sizes and step until explicit reset')
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  const native = opts.native
    .replace('resolution = 64', 'resolutions = [64,96]\nbucket_step = 32')
    .replace('directory = "data"', 'directory = ' + JSON.stringify(samples.replaceAll('\\', '/')))
    .replace('max_steps = 4', 'max_epochs = 1')
  await loadNative(page, native)
  await click(page, '训练准备')
  const quick = page.locator('dialog.prepare')
  const sizes = quick.locator('[data-setting="data.resolutions"] input')
  await sizes.fill('128 64 96 64')
  await click(quick, '开始预检')
  await valid()
  assert.match(await dialog.locator('.submit-summary').innerText(), /64 \/ 96 \/ 128 px/)
  assert.match(await dialog.locator('.submit-summary').innerText(), /分桶步长 32 px/)
  assert.match(await dialog.locator('.scale-summary').innerText(), /共生成 4 份/)
  await dialog.locator('.shape-stats > summary').click()
  assert.equal(await dialog.locator('.shape-stats tbody tr').count(), 4)
  await click(dialog, '原生 TOML')
  const submitted = await dialog.locator('pre').innerText()
  assert.match(submitted, /resolutions = \[/)
  assert.doesNotMatch(submitted, /^(resolution|megapixels) =/m)
  await click(dialog, '排队运行')
  await page.locator('[data-status=succeeded],[data-status=failed]').waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  const snap = await api('/runs/' + id + '/snapshot')
  assert.equal(snap.native.trim(), submitted.trim())
  const actual = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8'))
  assert.equal(actual.config.runtime.device, 'cpu')
  assert.deepEqual(actual.config.data, snap.config.data)
  assert.deepEqual(actual.config.data.resolutions, [64, 96, 128])
  assert.equal(actual.config.data.bucket_step, 32)
  const manifest = JSON.parse(await readFile(resolve(row.directory, 'inputs.json'), 'utf8'))
  assert.deepEqual(
    manifest.samples.map((r) => r.bucket),
    [
      [64, 64],
      [160, 64],
      [128, 64],
      [64, 32],
    ],
  )
  assert.equal(row.result.integrity, 'verified')
  console.log('PASS multi-size TOML, preflight, persisted snapshot, CPU cache and training outputs', id)
}, opts)
