import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { resolve } from 'node:path'
import { readFile, readdir } from 'node:fs/promises'
import { fixture, http, loadNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'

const opts = await fixture()
const minus = resolve(opts.home, 'negative')
const prepared = spawnSync(
  process.env.LP_PYTHON,
  [
    '-I',
    '-B',
    '-c',
    `
from pathlib import Path
from PIL import Image
import sys
out=Path(sys.argv[1])
out.mkdir()
for file in Path(sys.argv[2]).glob('*.png'):
    with Image.open(file) as original:
        Image.new('RGB',original.size,'#034f8b').save(out/file.name)
`,
    minus,
    resolve(process.env.LP_FIXTURE, 'data'),
  ],
  { windowsHide: true },
)
assert.equal(prepared.status, 0, prepared.stderr.toString())
opts.args.push('--data', minus)
const native = opts.native.replace(
  'directory = "data"',
  [
    'slider_mode = "paired"',
    'slider_positive_dir = "data"',
    'slider_negative_dir = ' + JSON.stringify(minus.replaceAll('\\', '/')),
    'slider_target = "sky"',
  ].join('\n'),
)

await withPage(async (page, server) => {
  const { api } = await http(server)
  await page.setViewportSize({ width: 1680, height: 1000 })
  const button = (name, ctx = page) => ctx.getByRole('button', { name, exact: true })
  const card = page.locator('.block.slider')
  const inspector = page.locator('.inspector')
  const check = page.locator('dialog.check')
  const field = (name) => inspector.locator('[id="in-data.slider_' + name + '"]')
  const fill = async (key, value) => {
    await field(key).fill(value)
    await field(key).blur()
  }
  const inspect = async () => {
    await page.locator('.topbar .primary').click()
    await check.locator('.check-tag.ready, .check-tag.failed').waitFor({ timeout: 30000 })
    assert.equal(await check.locator('.check-tag.failed').count(), 0, await check.innerText())
    return check.locator('.slider-summary')
  }
  await loadNative(page, native)
  await card.locator('header strong').click()
  assert.equal(await button('配对图片', card).getAttribute('aria-pressed'), 'true')
  assert.equal(await field('target').inputValue(), 'sky')
  assert.equal(await field('positive').count(), 0)
  await fill('protect', 'a green tree')
  await fill('protect_weight', '0.25')
  await button('交换正负两端', inspector).click()
  const paired = await inspect()
  assert.match(await check.locator('.submit-summary').innerText(), /训练分桶 2 种，最大 64 × 64/)
  assert.match(await paired.innerText(), /3 对.*6 张/)
  assert.match(await paired.innerText(), /保护词 × 0\.25 · a green tree/)
  await paired.screenshot({ path: 'local/slider-pair-preflight.png' })
  await button('原生 TOML', check).click()
  const first = await check.locator('pre').innerText()
  assert.match(first, /slider_mode = "paired"/)
  assert.match(first, /slider_positive_dir = .*negative/)
  assert.doesNotMatch(first, /slider_positive =|slider_steps =/)
  await button('返回画布', check).click()

  await button('文本方向', card).click()
  assert.equal(await button('文本方向', inspector).getAttribute('aria-pressed'), 'true')
  assert.equal(await field('negative_dir').count(), 0)
  await fill('negative', 'blue sky')
  await fill('positive', 'blue sky')
  await inspector.getByText('两端提示词不能相同', { exact: false }).first().waitFor()
  await fill('positive', 'red sky')
  await fill('steps', '3')
  await button('交换正负两端', inspector).click()
  assert.equal(await field('positive').inputValue(), 'blue sky')
  assert.equal(await field('negative').inputValue(), 'red sky')
  await button('配对图片', inspector).click()
  assert.equal(await field('positive').count(), 0)
  await button('文本方向', inspector).click()
  assert.equal(await field('positive').inputValue(), 'blue sky')
  assert.equal(await field('steps').inputValue(), '3')
  await card.screenshot({ path: 'local/slider-text-card.png' })
  await inspector.screenshot({ path: 'local/slider-text-inspector.png' })
  const text = await inspect()
  assert.match(await check.locator('.submit-summary').innerText(), /噪声尺寸 64 × 64/)
  assert.match(await text.innerText(), /无需图片/)
  assert.match(await text.innerText(), /red sky/)
  assert.match(await text.innerText(), /blue sky/)
  await text.screenshot({ path: 'local/slider-text-preflight.png' })
  await button('原生 TOML', check).click()
  const toml = await check.locator('pre').innerText()
  assert.match(toml, /slider_mode = "text"/)
  assert.match(toml, /slider_positive = "blue sky"/)
  assert.match(toml, /slider_steps = 3/)
  assert.match(toml, /slider_protect = "a green tree"/)
  assert.match(toml, /slider_protect_weight = 0\.25/)
  assert.doesNotMatch(toml, /slider_(positive|negative)_dir|^directory =/m)
  await button('排队运行', check).click()
  await page
    .locator('.run-body[data-status=succeeded],.run-body[data-status=failed]')
    .waitFor({ timeout: 120000 })
  const id = await page.locator('.run-body').getAttribute('data-current')
  const row = await api('/runs/' + id)
  assert.equal(row.status, 'succeeded', row.error)
  assert.equal(row.progress.slider_mode, 'text')
  assert.ok(
    (await page.locator('[aria-label="曲线指标"] option').allTextContents()).includes('噪声样本（份/s）'),
  )
  const snapshot = await api('/runs/' + id + '/snapshot')
  assert.equal(snapshot.native.trim(), toml.trim())
  const cfg = JSON.parse(await readFile(resolve(row.directory, 'resolved.json'), 'utf8')).config
  assert.deepEqual(cfg.data, snapshot.config.data)
  assert.equal(cfg.data.slider_mode, 'text')
  assert.equal(cfg.data.slider_negative, 'red sky')
  assert.equal(cfg.data.slider_positive_dir, '')
  assert.equal(cfg.data.slider_steps, 3)
  assert.equal(cfg.data.slider_protect, 'a green tree')
  assert.equal(cfg.data.slider_protect_weight, 0.25)
  assert.ok(
    (await readdir(resolve(row.directory, 'exports'))).some((name) => name.endsWith('.safetensors')),
  )
  await page.evaluate(() => {
    localStorage.setItem('lp.canvas.theme', 'dark')
    localStorage.setItem('lp.canvas.inspector-width', '310')
  })
  await page.setViewportSize({ width: 1310, height: 873 })
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await page.locator('.flowname').click()
  await page.locator('.file-menu').screenshot({ path: 'local/slider-menu.png' })
  await button('MOSS-Image Base · Slider LoRA', page.locator('.file-menu')).click()
  await card.locator('header strong').click()
  await button('配对图片', inspector).waitFor()
  assert.equal(await button('交换正负两端', inspector).isDisabled(), true)
  await page.screenshot({ path: 'local/slider-dark.png' })
  await button('训练准备').click()
  const controls = page.locator('[data-resource=slider]')
  await controls.waitFor()
  assert.equal(await controls.locator('.pick-path').count(), 2)
  const setup = (key) => controls.locator('[id="setup-slider-in-data.slider_' + key + '"]')
  for (const [name, folder] of [
    ['negative', minus],
    ['positive', resolve(process.env.LP_FIXTURE, 'data')],
  ]) {
    const opener = setup(name + '_dir')
    await opener.click()
    const path = page.getByLabel('已授权的绝对路径')
    await path.fill(folder)
    await button('使用路径').click()
    await path.waitFor({ state: 'hidden' })
    assert.ok(!(await opener.innerText()).includes('选择本地目录'))
  }
  await page.screenshot({ path: 'local/slider-setup.png' })
  await button('文本方向', controls).click()
  assert.equal(await controls.locator('.pick-path').count(), 0)
  for (const [key, value] of Object.entries({ target: 'sky', negative: 'blue sky', positive: 'red sky' })) {
    await setup(key).fill(value)
    await setup(key).blur()
  }
  assert.equal(await controls.locator('.path-issue').count(), 0)
  await page.screenshot({ path: 'local/slider-setup-text.png' })
  await button('配对图片', controls).click()
  assert.equal(await setup('target').inputValue(), 'sky')
  assert.equal(await controls.locator('.path-issue').count(), 0)
  assert.ok(!(await setup('negative_dir').innerText()).includes('选择本地目录'))
  await button('文本方向', controls).click()
  assert.equal(await setup('negative').inputValue(), 'blue sky')
  assert.equal(await setup('positive').inputValue(), 'red sky')
  await page.setViewportSize({ width: 560, height: 810 })
  await controls.scrollIntoViewIfNeeded()
  assert.equal(await controls.evaluate((el) => el.scrollWidth > el.clientWidth + 1), false)
  await page.screenshot({ path: 'local/slider-setup-small.png' })
  await page.setViewportSize({ width: 1440, height: 980 })
  await button('配对图片', controls).click()
  await button('从数据集库选择配对图片', controls).click()
  const sheet = page.locator('.resource-window')
  await button('新建配对图片', sheet).click()
  const form = page.locator('.entry-form')
  await form.locator('input[type="text"], input:not([type])').first().fill('测试正负配对')
  await form.getByLabel(/共用文本标签/).fill('shared neutral')
  for (const [idx, folder] of [minus, resolve(process.env.LP_FIXTURE, 'data')].entries()) {
    await form.locator('#pair-path-' + idx).click()
    const field = page.getByLabel('已授权的绝对路径')
    await field.fill(folder)
    await button('使用路径').click()
    await field.waitFor({ state: 'hidden' })
  }
  await button('保存', form).click()
  await sheet.locator('.pair-gallery .photo img').nth(1).waitFor()
  await sheet
    .locator('.pair-gallery')
    .getByText(/shared neutral/)
    .waitFor()
  await page.screenshot({ path: 'local/slider-gallery.png' })
  const scale = sheet.locator('.pair-gallery input[type="range"]')
  const photos = sheet.locator('.pair-gallery .photo img')
  await scale.press('ArrowRight')
  await page.waitForFunction(
    () => {
      const shots = Array.from(document.querySelectorAll('.pair-gallery .photo img'))
      return (
        shots.length === 2 &&
        shots.every((el) => el.src.endsWith('/large') && el.complete && el.naturalWidth > 0)
      )
    },
    undefined,
    { timeout: 8000 },
  )
  await sheet
    .locator('.pair-gallery .photo')
    .first()
    .hover({ position: { x: 50, y: 50 } })
  await page.waitForFunction(() =>
    document.querySelector('.pair-columns').style.getPropertyValue('--pair-origin'),
  )
  const origins = await photos.evaluateAll((els) =>
    els.map((el) => {
      const [x, y] = getComputedStyle(el).transformOrigin.split(' ').map(parseFloat)
      return [x / el.clientWidth, y / el.clientHeight]
    }),
  )
  assert.ok(
    Math.abs(origins[0][0] - origins[1][0]) < 0.001 && Math.abs(origins[0][1] - origins[1][1]) < 0.001,
  )
  assert.ok(Math.abs(origins[0][0] - 0.5) > 0.01)
  await scale.hover()
  assert.equal(
    await photos.first().evaluate((el) => getComputedStyle(el).getPropertyValue('--pair-origin')),
    '',
  )
  await scale.press('ArrowLeft')
  await page.setViewportSize({ width: 680, height: 780 })
  assert.equal(
    await sheet.locator('.pair-gallery').evaluate((el) => el.scrollWidth > el.clientWidth + 1),
    false,
  )
  await page.setViewportSize({ width: 1440, height: 980 })
  await button('填入正负目录', sheet).click()
  await sheet.waitFor({ state: 'hidden' })
  assert.equal(await setup('target').inputValue(), 'sky')
  assert.equal(await controls.locator('.path-issue').count(), 0)
  await page.keyboard.press('Escape')
  await page.locator('dialog.prepare').waitFor({ state: 'detached' })
  await button('新建工作流').click()
  const picker = page.locator('dialog.new-workflow')
  await button('Anima Base · Slider LoRA', picker).click()
  await button('文本方向', picker).click()
  await button('创建并配置', picker).click()
  await controls.waitFor()
  assert.equal(await button('文本方向', controls).getAttribute('aria-pressed'), 'true')
  assert.equal(await controls.locator('.pick-path').count(), 0)
  for (const key of ['target', 'negative', 'positive']) assert.ok(await setup(key).isVisible())
  console.log(
    'PASS Slider LoRA paired + text, swap/draft, preflight/native snapshot/CPU training, new template',
  )
}, opts)
