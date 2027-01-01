import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { http } from './flows.mjs'

await mkdir('local', { recursive: true })
const home = await mkdtemp(resolve('local', 'qa-gallery-'))
const folder = resolve(home, '相册')
await mkdir(folder)
console.log('Gallery fixture', home)
execFileSync(
  process.env.LP_PYTHON,
  [
    '-I',
    '-B',
    '-X',
    'utf8',
    '-c',
    String.raw`
from pathlib import Path
import sys
from PIL import Image, ImageDraw
root = Path(sys.argv[1])
for group in ('分组', '小样', '空目录'):
    (root / group).mkdir()
for i in range(51):
    path = root / f"sample-{i:02}.png"
    w, h = [(640, 400), (380, 590), (560, 560)][i % 3]
    sky, far, near = [
        ("#efd5bb", "#b3786e", "#4c5068"), ("#a3cbd5", "#6399a9", "#2d576b"),
        ("#e4dcc8", "#99aa9a", "#384c4a"), ("#b6bdda", "#757caa", "#39477c"),
    ][i % 4]
    test = Image.new("RGB", (w,h), sky)
    draw = ImageDraw.Draw(test)
    x, y = int(w*(.22 + .12*(i%5))), int(h*(.19 + .05*(i%3)))
    radius = int(min(w,h)*.102)
    draw.ellipse((x-radius,y-radius,x+radius,y+radius), fill="#fff5db")
    draw.polygon([(0,h*.7),(w*.39,h*.32),(w,h*.82),(w,h),(0,h)],fill=far)
    draw.polygon([(0,h*.92),(w*.7,h*(.44+.04*(i%4))),(w,h*.65),(w,h),(0,h)],fill=near)
    test.save(path)
    if i not in [3,11]:
        path.with_suffix(".txt").write_text("landscape, sky, mountains, sample " + str(i), encoding="utf8")
test.save(root/"分组"/"海岸.png")
(root/"分组"/"海岸.TXT").write_text("海岸, 天空", encoding="utf8")
test.save(root/"小样"/"样本.jpg")
`,
    folder,
  ],
  { windowsHide: true },
)
await writeFile(resolve(folder, 'sample-16.png'), 'broken')
await writeFile(resolve(folder, 'sample-17.jpg'), 'duplicate')

await withPage(
  async (page, server) => {
    const { api } = await http(server)
    const ref = (await api('/resources')).roots.find((x) => x.role === 'data').ref
    const entry = (name, params) => api('/library/save', { kind: 'dataset', name, payload: params })
    const params = { 'data.directory': ref, 'data.recursive': true, 'data.caption_format': 'tags' }
    const fixed = {
      'data.directory': ref + '/小样',
      'data.caption_format': 'fixed',
      'data.fixed_caption': '白昼山景',
    }
    await entry('空目录', { 'data.directory': ref + '/空目录' })
    await entry('固定提示词样本', fixed)
    await api('/library/save', {
      kind: 'dataset',
      name: '训练与验证',
      collection: {
        primary: 0,
        note: '',
        entries: [
          { name: '全部场景', params: { ...params, 'data.recursive': false } },
          { name: '验证图', params: fixed },
        ],
      },
    })
    const original = await entry('山色与天空', params)
    const button = (name, root = page) => root.getByRole('button', { name, exact: true })
    const click = (name, root) => button(name, root).click()
    const row = (name) => page.locator('.shelf-list button').filter({ hasText: name }).click()
    const shelf = page.locator('.resource-window')
    const album = shelf.locator('.dataset-gallery')
    const shot = (name) => page.screenshot({ path: resolve(home, name + '.png') })
    const viewer = page.locator('.gallery-viewer')
    const search = album.getByLabel('搜索图片', { exact: true })
    const thumbs = []
    const labels = []
    const large = []
    page.on('request', (req) => {
      if (/\/gallery\/[^/]+\/\d+\/thumb$/.test(req.url())) thumbs.push(req.url())
      if (req.url().endsWith('/caption')) labels.push(req.url())
      if (req.url().endsWith('/large')) large.push(req.url())
    })
    await click('数据集管理')
    await album.locator('.gallery-thumb img').first().waitFor()
    await album.getByText('sample 0', { exact: true }).waitFor()
    assert.equal(await album.locator('.gallery-tile').count(), 48)
    assert.equal(await album.locator('.gallery-dimensions').innerText(), '640 × 400')
    assert.equal(await album.locator('.gallery-tags span').count(), 4)
    await page.waitForFunction(() => document.querySelectorAll('.gallery-thumb img').length >= 8)
    assert.ok(thumbs.length >= 8 && thumbs.length < 48)
    assert.equal(labels.length, 1)
    assert.equal(large.length, 0)
    await shot('light')
    // A delayed caption response must not replace the newest selection.
    const slowLabel = '**/api/v1/library/gallery/*/4/caption'
    let release
    const wait = new Promise((resolve) => {
      release = resolve
    })
    await page.route(slowLabel, async (route) => {
      await wait
      await route.fulfill({ json: { name: 'wrong.txt', text: 'stale caption' } }).catch(() => {})
    })
    const reading = page.waitForRequest(slowLabel)
    await click('sample-04.png', album)
    await reading
    await click('sample-01.png', album)
    await album.getByText('sample 1', { exact: true }).waitFor()
    release()
    await page.unroute(slowLabel)
    await album.getByText('sample 1', { exact: true }).waitFor()
    assert.equal(await viewer.count(), 0)
    await click('查看大图 sample-01.png', album)
    await viewer.locator('img.ready').waitFor()
    assert.equal(await viewer.locator('img').getAttribute('alt'), 'sample-01.png')
    assert.doesNotMatch(await album.innerText(), /stale caption/)
    await page.keyboard.press('ArrowRight')
    await viewer.locator('img.ready[alt="sample-02.png"]').waitFor()
    const zoom = viewer.locator('.gallery-zoom span')
    const picture = viewer.locator('img.ready')
    const atZoom = (n) =>
      page.waitForFunction((expected) => {
        const image = document.querySelector('.gallery-stage img.ready')
        return image && new DOMMatrix(image.style.transform).a === expected
      }, n)
    const fitted = await picture.boundingBox()
    await click('放大', viewer)
    await atZoom(1.25)
    assert.equal(await zoom.innerText(), '125%')
    assert.ok((await picture.boundingBox()).width >= 1.24 * fitted.width)
    const burst = await viewer.locator('.gallery-stage').evaluate(async (stage) => {
      const measure = stage.getBoundingClientRect.bind(stage)
      const { x, y, width, height } = measure()
      let reads = 0
      stage.getBoundingClientRect = () => {
        reads++
        return measure()
      }
      try {
        for (let i = 0; i < 12; i++)
          stage.dispatchEvent(
            new WheelEvent('wheel', {
              deltaY: -15,
              clientX: x + width / 2,
              clientY: y + height / 2,
              bubbles: true,
              cancelable: true,
            }),
          )
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))
        return { reads, scale: new DOMMatrix(stage.querySelector('img').style.transform).a }
      } finally {
        delete stage.getBoundingClientRect
      }
    })
    assert.equal(burst.reads, 1)
    assert.ok(Math.abs(burst.scale - 1.25 * Math.exp(0.36)) < 0.0001)
    await picture.hover()
    await page.mouse.wheel(0, -180)
    await page.waitForFunction(() => parseInt(document.querySelector('.gallery-zoom span').innerText) > 200)
    const beforePan = (await picture.boundingBox()).y
    await page.mouse.down()
    await page.mouse.move(710, 385, { steps: 3 })
    await page.mouse.up()
    assert.ok((await picture.boundingBox()).y < beforePan - 12)
    await click('适应窗口', viewer)
    await atZoom(1)
    assert.equal(await zoom.innerText(), '100%')
    await picture.dblclick()
    await atZoom(2)
    assert.equal(await zoom.innerText(), '200%')
    await page.emulateMedia({ reducedMotion: 'reduce' })
    await page.keyboard.press('0')
    assert.equal(await zoom.innerText(), '100%')
    const session = await page.context().newCDPSession(page)
    await session.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 })
    const area = await viewer.locator('.gallery-stage').boundingBox()
    const touch = (type, ...contacts) =>
      session.send('Input.dispatchTouchEvent', {
        type,
        touchPoints: contacts.map(([id, x, y]) => ({
          id,
          x: area.x + area.width / 2 + x,
          y: area.y + area.height / 2 + y,
        })),
      })
    await touch('touchStart', [1, -100, 0])
    await touch('touchStart', [1, -100, 0], [2, 100, 0])
    await touch('touchMove', [1, -175, 0], [2, 175, 0])
    await touch('touchEnd', [1, -175, 0])
    await touch('touchMove', [2, 175, 44])
    await touch('touchEnd')
    await atZoom(1.75)
    assert.ok((await picture.boundingBox()).y > fitted.y - fitted.height * 0.375 + 30)
    await session.send('Emulation.setTouchEmulationEnabled', { enabled: false })
    await session.detach()
    await page.keyboard.press('0')
    assert.equal(await zoom.innerText(), '100%')
    await page.emulateMedia({ reducedMotion: 'no-preference' })
    await shot('large')
    await page.keyboard.press('Escape')
    await viewer.waitFor({ state: 'hidden' })
    await album.getByText('sample 2', { exact: true }).waitFor()
    const activePhoto = album.locator('.gallery-select[aria-pressed=true]:focus')
    const expectPhoto = async (expected) => {
      await activePhoto.waitFor()
      assert.equal(await activePhoto.getAttribute('aria-label'), expected)
      assert.equal(await album.locator('.gallery-select[tabindex="0"]').count(), 1)
    }
    await expectPhoto('sample-02.png')
    await page.keyboard.press('Home')
    await expectPhoto('sample-00.png')
    const cols = await album
      .locator('.gallery-tile')
      .evaluateAll((tiles) => tiles.filter((tile) => tile.offsetTop === tiles[0].offsetTop).length)
    await page.keyboard.press('ArrowDown')
    await expectPhoto('sample-' + String(cols).padStart(2, '0') + '.png')
    await page.keyboard.press('ArrowUp')
    await expectPhoto('sample-00.png')
    await page.keyboard.press('End')
    await expectPhoto('sample-46.png')
    await page.keyboard.press('ArrowRight')
    await expectPhoto('sample-47.png')
    await page.keyboard.press('Enter')
    await viewer.locator('img.ready[alt="sample-47.png"]').waitFor()
    await page.keyboard.press('ArrowLeft')
    await viewer.locator('img.ready[alt="sample-46.png"]').waitFor()
    await page.keyboard.press('Escape')
    await expectPhoto('sample-46.png')
    await page.keyboard.press('PageDown')
    await expectPhoto('sample-47.png')
    await page.keyboard.press('PageUp')
    await expectPhoto('sample-46.png')
    await page.keyboard.press('Control+f')
    assert.ok(await search.evaluate((node) => node === document.activeElement))
    console.log(
      'PASS responsive thumbnail navigation, page crossings and focus after changing pages in viewer',
    )
    await click('sample-16.png', album)
    await album
      .locator('.gallery-cover')
      .getByText(/图片损坏/)
      .waitFor()
    await click('缺标签 3', album)
    await album.getByText(/缺少同名/).waitFor()
    assert.equal(await album.locator('.gallery-tile').count(), 3)
    await click('同名冲突 2', album)
    await album.getByText(/请检查文件名/).waitFor()
    await click('全部 54', album)
    await search.fill('分组/海')
    await album.getByText('海岸', { exact: true }).waitFor()
    assert.equal(await album.locator('.gallery-tile').count(), 1)
    await search.press('Escape')
    await album.getByText('sample 0', { exact: true }).waitFor()
    assert.equal(await search.inputValue(), '')
    await search.fill('no-files')
    await click('清除筛选', album)
    await album.getByText('sample 0', { exact: true }).waitFor()
    await click('图片下一页', album)
    await album.getByText('sample 47', { exact: true }).waitFor()
    await click('放大所选图片', album)
    await viewer.locator('img.ready').waitFor()
    await page.keyboard.press('ArrowLeft')
    await viewer.locator('img.ready[alt="sample-46.png"]').waitFor()
    await page.keyboard.press('ArrowRight')
    await viewer.locator('img.ready[alt="sample-47.png"]').waitFor()
    await page.keyboard.press('Escape')
    console.log(
      'PASS lazy thumbnails, paired tags, search, broken and conflicting files, filters and cross-page viewer',
    )
    // Hold the first real chunk while pausing. The album must not schedule
    // the next chunk until explicitly resumed, even with a search active.
    const qualityUrl = '**/api/v1/library/gallery/*/quality'
    const gate = Promise.withResolvers()
    let chunks = 0
    await page.route(qualityUrl, async (route) => {
      chunks++
      if (chunks === 1) await gate.promise
      await route.continue()
    })
    const requested = page.waitForRequest(qualityUrl)
    await click('质量检查', album)
    await requested
    await click('暂停', album)
    gate.resolve()
    const control = album.locator('.quality-action')
    await control.filter({ hasText: /继续.+\/54/ }).waitFor()
    await search.fill('nothing-matches')
    await album.getByRole('button', { name: '清除筛选' }).waitFor()
    await click('清除筛选', album)
    await album.getByText('sample 0', { exact: true }).waitFor()
    await click('图片下一页', album)
    await album.getByText('sample 47', { exact: true }).waitFor()
    assert.equal(chunks, 1)
    await control.filter({ hasText: '继续' }).click()
    const quality = album.getByLabel('按质量检查结果筛选')
    await quality.waitFor()
    assert.ok(chunks >= 3)
    await page.unroute(qualityUrl)
    await album.getByText('sample 47', { exact: true }).waitFor()
    await quality.selectOption('duplicate')
    await album
      .locator('.quality-notes')
      .getByText(/文件内容相同/)
      .waitFor()
    assert.equal(await album.locator('.gallery-tile').count(), 2)
    await album.locator('.gallery-summary summary').click()
    await album.locator('.gallery-summary').getByText('landscape').waitFor()
    await shot('quality')
    await quality.selectOption('unreadable')
    await album
      .locator('.quality-notes')
      .getByText(/图片无法读取/)
      .waitFor()
    assert.equal(await album.locator('.gallery-tile').count(), 2)
    // Let both broken thumbnails finish. A late read would refresh the LRU position.
    await page.waitForFunction(() =>
      [...document.querySelectorAll('.gallery-select small')].every((el) => el.innerText === '无法预览'),
    )
    console.log('PASS full gallery quality scan, duplicate peers, tag counts and unreadable images')
    // Simulate an expired session index. Refresh picks up a new sidecar on disk.
    for (let n = 0; n < 4; n++) await api('/library/gallery', { payload: fixed })
    await search.fill('sample')
    await album.getByText(/预览已过期/).waitFor()
    await writeFile(resolve(folder, 'sample-03.txt'), 'new label, blue')
    await click('重新读取', album)
    await button('缺标签 2', album).waitFor()
    await click('sample-03.png', album)
    await album.getByText('new label', { exact: true }).waitFor()
    await row('固定提示词样本')
    await album.getByText('白昼山景', { exact: true }).first().waitFor()
    await album.locator('.gallery-cover img').waitFor()
    await row('空目录')
    await album.getByText('当前目录没有可预览的图片').waitFor()
    await row('训练与验证')
    await album.getByText('sample 0', { exact: true }).waitFor()
    const scan = '**/api/v1/library/gallery'
    const scanRequests = []
    let finish
    const pending = new Promise((resolve) => {
      finish = resolve
    })
    await page.route(scan, async (route) => {
      scanRequests.push(route.request().postDataJSON().payload)
      if (scanRequests.length === 1) {
        await pending
        await route.abort().catch(() => {})
      } else await route.continue()
    })
    const started = page.waitForRequest(scan)
    await click('刷新图片列表', album)
    await started
    await click('选择数据集 验证图')
    await album.locator('.gallery-caption').getByText('白昼山景').waitFor()
    finish()
    await page.unroute(scan)
    assert.equal(scanRequests.length, 2)
    assert.equal(scanRequests[1]['data.fixed_caption'], undefined)
    assert.equal(scanRequests[1]['data.directory'], fixed['data.directory'])
    console.log('PASS stale selection, directory changes, index recovery, refresh and minimal scan payload')
    await album.locator('.gallery-caption').getByText('白昼山景').waitFor()
    await row('山色与天空')
    await album.getByText('sample 0', { exact: true }).waitFor()
    assert.equal((await api('/library/' + original.id)).revision, 1)
    await page.evaluate(() => document.documentElement.setAttribute('data-theme', 'dark'))
    await page.waitForFunction(() => document.querySelectorAll('.gallery-thumb img').length >= 8)
    await shot('dark')
    for (const width of [320, 360, 640, 740, 900, 1024, 1200, 1440]) {
      await page.setViewportSize({ width, height: width < 1300 ? 760 : 900 })
      const issues = await page
        .locator(
          '.dataset-gallery,.gallery-detail,.gallery-list,.gallery-grid,.gallery-caption,.gallery-filters,.gallery-tools,.shelf-detail,.shelf-body',
        )
        .evaluateAll((els) =>
          els
            .filter(
              (el) =>
                el.scrollWidth > el.clientWidth + 2 || el.getBoundingClientRect().right > innerWidth + 1,
            )
            .map((el) => [el.className, el.clientWidth, el.scrollWidth]),
        )
      assert.deepEqual(issues, [], 'overflow ' + width + ': ' + JSON.stringify(issues))
      if ([360, 900, 1024].includes(width)) await shot('width-' + width)
    }
    await page.evaluate(() => document.documentElement.setAttribute('data-theme', 'light'))
    await page.evaluate(() => {
      Object.defineProperty(navigator, 'clipboard', {
        value: {
          writeText: async (text) => {
            window.copied = text
          },
        },
      })
    })
    await click('复制文本标签', album)
    assert.equal(await page.evaluate(() => window.copied), 'landscape, sky, mountains, sample 0')
    const form = page.locator('.entry-form')
    await click('新建数据集', shelf)
    assert.equal(await button('预览图片', form).isDisabled(), true)
    await form.locator('[id="in-data.directory"]').click()
    await form.getByLabel('已授权的绝对路径').fill(resolve(folder, '小样'))
    await click('使用路径', form)
    await form.locator('.paths').waitFor({ state: 'hidden' })
    await click('预览图片', form)
    await page.locator('.dataset-preview-window .gallery-cover img[alt="样本.jpg"]').waitFor()
    await page.keyboard.press('Escape')
    await page.locator('.dataset-preview-window').waitFor({ state: 'hidden' })
    await page.keyboard.press('Escape')
    await click('放弃更改')
    await form.waitFor({ state: 'hidden' })
    assert.equal((await api('/library?kind=dataset')).total, 4)
    await click('编辑', shelf)
    await form.getByLabel('包含子目录').uncheck()
    await click('预览图片', form)
    const popup = page.locator('.dataset-preview-window')
    await popup.getByText('sample 0', { exact: true }).waitFor()
    await button('全部 52', popup).waitFor()
    await click('查看大图 sample-00.png', popup)
    await viewer.locator('img.ready').waitFor()
    await page.keyboard.press('Escape')
    await viewer.waitFor({ state: 'hidden' })
    await popup.waitFor()
    await page.keyboard.press('Escape')
    await popup.waitFor({ state: 'hidden' })
    await form.waitFor()
    assert.equal(await form.getByLabel('包含子目录').isChecked(), false)
    await page.keyboard.press('Escape')
    await click('放弃更改')
    await form.waitFor({ state: 'hidden' })
    await button('全部 54', album).waitFor()
    assert.deepEqual((await api('/library/' + original.id)).payload, params)
    await click('应用目录与标签', shelf)
    await shelf.waitFor({ state: 'hidden' })
    const subset = page.locator('.block.subset').first()
    const cover = page.locator('.dataset-hover')
    const hover = () => subset.locator('header strong').hover()
    const leave = () => page.mouse.move(8, 8)
    const requestsBefore = [thumbs.length, labels.length, large.length]
    const covers = []
    page.on('request', (request) => {
      if (request.url().endsWith('/library/gallery/cover')) covers.push(request.postDataJSON().payload)
    })
    await hover()
    await leave()
    await page.waitForTimeout(400)
    assert.equal(covers.length, 0)
    // A response issued for a node we have left must never flash over the next node.
    const coverURL = '**/api/v1/library/gallery/cover'
    await page.route(
      coverURL,
      async (route) => {
        await leave()
        await route.fulfill({ json: { name: 'late.png', url: '', width: 1, height: 1 } }).catch(() => {})
      },
      { times: 1 },
    )
    const pendingCover = page.waitForRequest(coverURL)
    await hover()
    await pendingCover
    await page.waitForTimeout(120)
    assert.equal(await cover.count(), 0)
    covers.length = 0
    await hover()
    await cover.locator('img[alt="sample-00.png"]').waitFor()
    assert.match(await cover.innerText(), /640 × 400/)
    assert.deepEqual(covers, [{ 'data.directory': ref, 'data.recursive': true }])
    assert.deepEqual([thumbs.length, labels.length, large.length], requestsBefore)
    assert.equal(await cover.evaluate((el) => getComputedStyle(el).pointerEvents), 'none')
    const frame = await page.locator('.stage').boundingBox()
    const bounds = await cover.boundingBox()
    assert.ok(
      bounds.x >= frame.x &&
        bounds.y >= frame.y &&
        bounds.x + bounds.width <= frame.x + frame.width &&
        bounds.y + bounds.height <= frame.y + frame.height,
    )
    await shot('dataset-hover')
    await leave()
    await cover.waitFor({ state: 'detached' })
    await hover()
    await cover.waitFor()
    assert.equal(covers.length, 1)
    await page.mouse.down()
    await cover.waitFor({ state: 'detached' })
    const headerBox = await subset.locator('header strong').boundingBox()
    await page.mouse.move(headerBox.x + 20, headerBox.y + 24, { steps: 3 })
    await page.waitForTimeout(400)
    assert.equal(await cover.count(), 0)
    await page.mouse.up()
    console.log(
      'PASS dataset hover first image, fast pass, canceled response, bounded position, cache and drag dismissal',
    )
    // Keep three reads pending. A new filter must take priority over the old
    // viewport without opening more connections or showing stale results.
    const thumbnails = '**/api/v1/library/gallery/*/*/thumb'
    let resume,
      requests = 0
    const paused = new Promise((resolve) => {
      resume = resolve
    })
    await page.route(thumbnails, async (route) => {
      requests++
      await paused
      await route.continue().catch(() => {})
    })
    await click('预览数据集图片', subset)
    await popup.getByText('sample 0', { exact: true }).waitFor()
    await click('缺标签 2', popup)
    await popup.getByText(/缺少同名/).waitFor()
    await page.evaluate(
      () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
    )
    assert.equal(requests, 3)
    resume()
    await popup.locator('.gallery-cover img[alt="sample-11.png"]').waitFor()
    await page.unroute(thumbnails)
    assert.equal(await popup.locator('.gallery-tile').count(), 2)
    console.log('PASS three-request limit and priority after a filter change')
    await page.keyboard.press('Escape')
    await popup.waitFor({ state: 'hidden' })
    await subset.locator('header strong').click()
    const reopen = page.locator('.expand-right')
    if (await reopen.isVisible()) await reopen.click()
    const firstThumb = '**/api/v1/library/gallery/*/0/thumb'
    let finishThumb
    const held = new Promise((resolve) => {
      finishThumb = resolve
    })
    let firstReads = 0
    await page.route(firstThumb, async (route) => {
      firstReads++
      await held
      await route.continue().catch(() => {})
    })
    const pendingThumb = page.waitForRequest(firstThumb)
    await click('预览图片', page.locator('.inspector'))
    await popup.getByText('sample 0', { exact: true }).waitFor()
    await button('全部 54', popup).waitFor()
    await pendingThumb
    const previewSearch = popup.getByLabel('搜索图片', { exact: true })
    await previewSearch.fill('sample-00')
    await button('全部 1', popup).waitFor()
    finishThumb()
    await popup.locator('.gallery-cover img[alt="sample-00.png"]').waitFor()
    assert.equal(firstReads, 1, 'a retained thumbnail should reuse the in-flight request')
    await page.unroute(firstThumb)
    await previewSearch.press('Escape')
    await button('全部 54', popup).waitFor()
    console.log('PASS filter changes share a pending thumbnail within the same album')
    await shot('node')
    await page.keyboard.press('Escape')
    await popup.waitFor({ state: 'hidden' })
    console.log(
      'PASS groups and fixed captions, clipboard, mobile bounds, unsaved draft, nested dialogs and node preview',
    )
  },
  { home, args: ['--data', folder], showScrollbars: true },
)
