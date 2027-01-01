import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rename } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { http } from './flows.mjs'

// Independent of training fixtures. Every directory used here belongs to this test.
await mkdir('local', { recursive: true })
const home = await mkdtemp(resolve('local', 'library-order-'))
const args = []
for (let i = 1; i <= 9; i++) {
  const dir = resolve(home, '素材盘 ' + i + (i === 9 ? '号' : ''))
  await mkdir(dir)
  args.push('--data', dir)
}
const directory = resolve(home, '素材盘 9号')
for (let i = 1; i <= 205; i++) await mkdir(resolve(directory, '插画 ' + i))
console.log('Library order fixture', home)
await withPage(
  async (page, server) => {
    const { api } = await http(server)
    const ref = (await api('/resources')).roots.find((r) => r.role === 'data').ref
    const save = (name) =>
      api('/library/save', { kind: 'dataset', name, payload: { 'data.directory': ref } })
    for (let i = 53; i >= 1; i--) await save('白云 ' + i)
    const last = await save('青山 10')
    await save('青山 2')
    const button = (name, root = page) => root.getByRole('button', { name, exact: true })
    const click = (name, root = page) => button(name, root).click()
    const shelf = page.locator('.resource-window')
    const index = shelf.locator('.shelf-list')
    const names = index.locator('strong')
    const detail = shelf.locator('.shelf-detail')
    const first = async (name) => {
      await index.locator('button:first-child').getByText(name, { exact: true }).waitFor()
      await index.and(page.locator('[aria-busy=false]')).waitFor()
    }
    const selected = (name) => detail.getByRole('heading', { name, exact: true }).waitFor()
    const search = shelf.getByLabel('搜索数据集', { exact: true })
    const screenshot = (file) =>
      page.screenshot({ path: resolve(home, file + '.png'), animations: 'disabled' })
    const bounds = async () => {
      const outside = await page
        .locator(
          '.resource-window,.shelf-index,.shelf-filter,.shelf-order,.shelf-pager,.shelf-body,.shelf-detail,.shelf-meta,.path-tools,.paths,.root-tools,.service-settings,.root-results',
        )
        .evaluateAll((elements) =>
          elements
            .filter((el) => {
              const r = el.getBoundingClientRect()
              return r.left < -1 || r.right > innerWidth + 1 || el.scrollWidth > el.clientWidth + 2
            })
            .map((el) => [el.className, el.clientWidth, el.scrollWidth]),
        )
      assert.deepEqual(outside, [])
    }
    // One temporarily unavailable root in the test home, with all others intact.
    await rename(resolve(home, '素材盘 8'), resolve(home, '临时离线'))
    await click('设置')
    await page.getByRole('tab', { name: '资源与服务' }).click()
    const settings = page.locator('.service-settings')
    const rootSearch = settings.getByLabel('搜索授权目录')
    await button('只看失效目录', settings).waitFor()
    await rootSearch.fill('数据集 素材盘')
    const grants = settings.locator('.grant')
    assert.equal(await grants.count(), 9)
    await settings.getByLabel('授权目录排序').selectOption('desc')
    assert.match(await grants.first().innerText(), /素材盘 9/)
    await click('只看失效目录', settings)
    assert.equal(await grants.count(), 1)
    assert.match(await grants.first().innerText(), /素材盘 8.*已丢失/)
    await rootSearch.press('Escape')
    assert.equal(await rootSearch.inputValue(), '')
    await click('只看失效目录', settings)
    await settings.getByLabel('授权目录排序').selectOption('original')
    assert.ok((await grants.count()) > 9)
    await screenshot('roots')
    await page.setViewportSize({ width: 320, height: 680 })
    await bounds()
    await screenshot('roots-narrow')
    await page.keyboard.press('Escape')
    await settings.waitFor({ state: 'hidden' })
    await page.setViewportSize({ width: 1440, height: 900 })
    console.log('PASS directory search by purpose and path, natural order and unavailable-only filter')
    await click('数据集管理')
    await selected('青山 2')
    await click('按首字母排序')
    await selected('白云 1')
    assert.deepEqual((await names.allTextContents()).slice(0, 3), ['白云 1', '白云 2', '白云 3'])
    assert.equal(await names.count(), 50)
    assert.equal(await index.locator('.shelf-initial').first().innerText(), 'B')
    await bounds()
    await screenshot('alphabet')
    await click('下一页', shelf)
    await selected('白云 51')
    assert.deepEqual((await names.allTextContents()).slice(-2), ['青山 2', '青山 10'])
    await page.keyboard.press('Control+f')
    assert.ok(await search.evaluate((el) => el === document.activeElement))
    await search.dispatchEvent('keydown', { key: 'Escape', isComposing: true, bubbles: true })
    assert.ok(await shelf.isVisible())
    const listBefore = await index.elementHandle()
    await search.fill('不匹配')
    await search.fill('１０  QS')
    await selected('青山 10')
    assert.equal(await names.count(), 1)
    assert.ok(await listBefore.evaluate((el) => el.isConnected))
    await search.press('Escape')
    await selected('白云 1')
    await click('按首字母排序')
    await selected('青山 10')
    assert.equal((await api('/library/' + last.id)).accessed, null)
    await search.fill('不存在的名称')
    await index.getByText('没有匹配的数据集').waitFor()
    await click('清空数据集搜索')
    await selected('青山 10')
    // A long list can be scanned from the keyboard without opening each
    // gallery or marking the previewed rows as visited.
    await search.focus()
    const focused = () => index.locator('button:focus strong').innerText()
    await page.keyboard.press('ArrowDown')
    assert.equal(await focused(), '青山 10')
    await page.keyboard.press('ArrowUp')
    assert.ok(await search.evaluate((el) => document.activeElement === el))
    await page.keyboard.press('ArrowUp')
    await page.keyboard.press('Home')
    await page.keyboard.press('ArrowDown')
    await page.keyboard.press('ArrowDown')
    assert.equal(await focused(), '白云 53')
    assert.equal(await index.locator('[aria-current=true] strong').innerText(), '青山 10')
    assert.equal((await api('/library/' + last.id)).accessed, null)
    // Artificially hold a visit so a rapid sort cannot overtake it.
    let resume
    const gate = new Promise((r) => {
      resume = r
    })
    await page.route(
      '**/api/v1/library/visit',
      async (route) => {
        await gate
        await route.continue()
      },
      { times: 1 },
    )
    const started = page.waitForRequest('**/api/v1/library/visit')
    await page.keyboard.press('Enter')
    await started
    await click('按访问时间排序')
    resume()
    await first('白云 53')
    await selected('白云 53')
    await detail.getByText(/访问于/).waitFor()
    assert.equal(await index.getByText('尚未访问', { exact: true }).count(), 49)
    await index.getByText('青山 10', { exact: true }).click()
    await selected('青山 10')
    await detail.getByText(/访问于/).waitFor()
    assert.equal(await names.first().innerText(), '白云 53')
    await click('刷新资源库')
    await first('青山 10')
    const after = await api('/library/' + last.id)
    assert.equal(after.revision, last.revision)
    assert.equal(after.updated, last.updated)
    assert.ok(after.accessed)
    await click('按访问时间排序')
    await first('白云 53')
    assert.equal(await names.nth(1).innerText(), '青山 10')
    await click('模型管理')
    assert.equal(await button('按更新时间排序').getAttribute('aria-pressed'), 'true')
    await click('工作流管理')
    await click('按首字母排序')
    await page.evaluate(() => localStorage.setItem('lp.canvas.theme', 'dark'))
    await page.reload()
    await page.locator('.connection i.lit').waitFor()
    await click('数据集管理')
    await first('白云 53')
    assert.equal(await button('按访问时间排序').getAttribute('aria-pressed'), 'true')
    await screenshot('recent')
    for (const width of [760, 360, 320]) {
      await page.setViewportSize({ width, height: 680 })
      await bounds()
      if (width === 320) {
        assert.ok(
          await index
            .locator('small')
            .first()
            .evaluate((el) => el.scrollWidth <= el.clientWidth),
        )
        await screenshot('narrow')
      }
    }
    console.log(
      'PASS search before paging, natural order, explicit access, reverse, independent persisted preferences and responsive layout',
    )
    await page.setViewportSize({ width: 1350, height: 800 })
    await click('按首字母排序')
    await selected('白云 1')
    await click('新建数据集')
    const form = page.locator('.entry-form')
    await form.locator('[id="in-data.directory"]').click()
    const paths = page.locator('.paths')
    await paths.getByLabel('授权目录排序').selectOption('desc')
    assert.match(await paths.locator('.root-choice .browse').first().innerText(), /素材盘 9/)
    await paths.getByLabel('搜索授权目录').fill('素材盘 9号')
    await paths.locator('.root-choice .browse').click()
    const directorySearch = paths.getByLabel('搜索当前目录', { exact: true })
    await directorySearch.waitFor()
    const folders = paths.locator('.directory-entries button')
    assert.equal(await folders.count(), 200)
    assert.equal(await folders.nth(1).innerText(), '插画 2')
    await click('按文件名首字母排序', paths)
    await folders.first().getByText('插画 205', { exact: true }).waitFor()
    await click('按文件名首字母排序', paths)
    await folders.first().getByText('插画 1', { exact: true }).waitFor()
    const directoryBefore = await paths.locator('.directory-entries').elementHandle()
    await directorySearch.fill('ch 205')
    await button('插画 205', paths).waitFor()
    assert.equal(await folders.count(), 1)
    assert.ok(await directoryBefore.evaluate((el) => el.isConnected))
    await bounds()
    await screenshot('path')
    await click('插画 205', paths)
    await paths
      .locator('.path-crumb')
      .getByText(/插画 205/)
      .waitFor()
    assert.equal(await directorySearch.inputValue(), '')
    await click('选用当前目录')
    await form.getByLabel('名称', { exact: true }).fill('Zeta 100')
    await click('保存', form)
    await selected('Zeta 100')
    await shelf.locator('.shelf-pager').getByText('51 – 56 / 56').waitFor()
    const result = await api('/library?kind=dataset&q=zeta')
    const item = await api('/library/' + result.items[0].id)
    assert.ok(item.payload['data.directory'].endsWith('/插画 205'))
    assert.equal(item.accessed, null)
    console.log('PASS 9 roots, 205 folders, direct path selection, sorted save returns to the right page')
  },
  { home, args },
)
