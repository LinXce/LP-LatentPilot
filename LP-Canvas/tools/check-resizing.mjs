import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { http } from './flows.mjs'
import { withPage } from './with-engine.mjs'

await withPage(
  async (page, server) => {
    const { api } = await http(server)
    const wait = () =>
      page.evaluate(
        () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => done(true)))),
      )
    const size = async (width, height = 960) => {
      await page.setViewportSize({ width, height })
      await wait()
    }
    const drag = async (grip, dx, dy, held) => {
      const box = await grip.boundingBox()
      const x = box.x + box.width / 2,
        y = box.y + box.height / 2
      await page.mouse.move(x, y)
      await page.mouse.down()
      await page.mouse.move(x + dx, y + dy, { steps: 6 })
      await wait()
      if (held) await held()
      await page.mouse.up()
      await wait()
    }
    const panel = (id) => page.locator('[data-pane=' + id + ']')
    const value = async (grip) => Number(await grip.getAttribute('aria-valuenow'))
    const widths = async () =>
      page.evaluate(() =>
        ['.nav-rail', '.library', '.inspector'].map((s) => document.querySelector(s)?.offsetWidth),
      )
    const card = page.locator('.block.adapter')
    const lower = page.locator('.block.dataset')
    const scale = card.locator('.corner')
    const rows = card.locator('.bottom')
    const extras = card.locator('.inline-extras')
    const dirty = page.locator('.page-tab[aria-selected=true] .dirty')
    const assertWires = async () => {
      const gap = await page.locator('g[data-edge]').evaluateAll((edges) => {
        let worst = 0
        for (const group of edges) {
          const [u, out, v, port] = group.dataset.edge.split(':')
          const path = group.querySelector('path')
          for (const [id, key, side, end] of [
            [u, out, 'out', 0],
            [v, port, 'in', 1],
          ]) {
            const pin = document.querySelector(
              '[data-node="' + id + '"] [data-side=' + side + '][data-pin="' + key + '"]',
            )
            if (!pin) continue
            const r = pin.getBoundingClientRect()
            const p = path
              .getPointAtLength(end * path.getTotalLength())
              .matrixTransform(path.getScreenCTM())
            worst = Math.max(worst, Math.hypot(p.x - r.x - r.width / 2, p.y - r.y - r.height / 2))
          }
        }
        return edges.length ? worst : Infinity
      })
      assert.ok(gap < 1, 'wire detached by ' + gap + 'px')
    }
    await size(1700)
    const defaults = await widths()
    await drag(panel('menu'), 46, 0)
    await drag(panel('library'), 50, 0)
    await drag(panel('inspector'), -75, 0)
    const resized = defaults.map((w, i) => w + [46, 50, 75][i])
    assert.deepEqual(await widths(), resized)
    await drag(panel('library'), -30, 0, () => page.keyboard.press('Escape'))
    assert.deepEqual(await widths(), resized)
    await page.getByTitle('收起节点库').click()
    await page.getByTitle('打开节点库').click()
    await page.getByTitle('折叠侧边栏').click()
    await page.getByTitle('展开侧边栏').click()
    await page.reload()
    await page.locator('.connection i.lit').waitFor()
    assert.deepEqual(await widths(), resized)
    assert.equal(await dirty.count(), 0)
    await panel('inspector').press('ArrowRight')
    assert.equal(await value(panel('inspector')), resized[2] - 10)
    for (const id of ['menu', 'library', 'inspector']) await panel(id).dblclick()
    assert.deepEqual(await widths(), defaults)
    assert.equal(await dirty.count(), 0)
    console.log('PASS column directions, cancellation, local persistence, reset and clean workflow')

    await page.getByTitle('适应视图 (F)').click()
    await wait()
    const start = await card.boundingBox()
    const oldY = (await lower.boundingBox()).y
    await drag(scale, start.width * 0.3, start.height * 0.3, async () => {
      assert.equal(await value(scale), 130)
      assert.equal(await dirty.count(), 0)
      await assertWires()
      await page.keyboard.press('Escape')
    })
    assert.deepEqual(await card.boundingBox(), start)
    for (const ratio of [0.8, 1.1]) {
      await drag(scale, start.width * (ratio - 1), start.height * (ratio - 1), assertWires)
      const current = await card.boundingBox()
      assert.equal(await value(scale), Math.round(ratio * 100))
      assert.ok(Math.abs(current.x - start.x) < 0.1 && Math.abs(current.y - start.y) < 0.1)
      assert.ok(Math.abs(current.width / start.width - ratio) < 0.002)
      assert.equal(await dirty.count(), 1)
      await page.keyboard.press('Control+z')
      assert.equal(await dirty.count(), 0)
      await page.keyboard.press('Control+y')
      assert.equal(await value(scale), Math.round(ratio * 100))
      await scale.dblclick()
      assert.equal(await value(scale), 100)
      // Reset is itself a reversible edit. Return to the original saved revision.
      await page.keyboard.press('Control+z')
      assert.equal(await value(scale), Math.round(ratio * 100))
      await page.keyboard.press('Control+z')
      assert.equal(await dirty.count(), 0)
    }
    await scale.press('ArrowRight')
    assert.equal(await value(scale), 105)
    const edge = card.locator('.edge')
    const beforeWidth = await card.boundingBox()
    await drag(edge, 42, 0, assertWires)
    const wide = await card.boundingBox()
    assert.ok(Math.abs(wide.width - beforeWidth.width - 42) <= 1)
    assert.equal(wide.height, beforeWidth.height)
    assert.equal(await value(scale), 105)
    await edge.dblclick()
    assert.equal(await value(edge), 236)
    await edge.press('ArrowRight')
    assert.equal(await value(edge), 246)
    const step = (38 * (await card.boundingBox()).height) / 208
    await drag(rows, 0, step * 3, assertWires)
    assert.equal(await value(rows), 3)
    assert.deepEqual(await extras.evaluate((e) => [e.clientHeight, e.scrollHeight > e.clientHeight]), [
      108,
      true,
    ])
    assert.ok((await lower.boundingBox()).y > oldY)
    await drag(rows, 0, -step * 2, () => page.keyboard.press('Escape'))
    assert.equal(await value(rows), 3)
    await rows.dblclick()
    const total = Number(await rows.getAttribute('aria-valuemax'))
    assert.ok(total > 5)
    assert.equal(await value(rows), total)
    assert.ok(await extras.evaluate((e) => e.scrollHeight === e.clientHeight))
    await assertWires()
    await page.keyboard.press('Control+z')
    assert.equal(await value(rows), 3)
    await page.keyboard.press('Control+y')
    assert.equal(await value(rows), total)
    const algorithm = card.locator('[data-param="components.adapter"] select')
    await algorithm.selectOption('lokr')
    assert.equal(await value(rows), Number(await rows.getAttribute('aria-valuemax')))
    assert.ok(await extras.evaluate((el) => el.clientHeight === el.scrollHeight))
    await card.focus()
    await page.keyboard.press('Control+z')
    assert.equal(await algorithm.inputValue(), 'lora')
    assert.equal(await value(rows), total)
    const folded = card.getByLabel('折叠或展开节点')
    await folded.click()
    assert.equal(await rows.count(), 0)
    await folded.click()
    assert.equal(await value(rows), total)
    await card.locator('.details-toggle').click()
    assert.equal(await value(rows), 0)
    await card.locator('.details-toggle').click()
    assert.equal(await value(rows), total)
    console.log(
      'PASS scaled socket positions, independent detail height, drag preview, fold, undo and redo',
    )

    const name = '画布尺寸回读'
    await page.keyboard.press('Control+s')
    const form = page.locator('dialog.entry-form')
    await form.getByLabel('名称', { exact: true }).fill(name)
    await form.getByRole('button', { name: '保存', exact: true }).click()
    await form.waitFor({ state: 'detached' })
    const [row] = (await api('/library?kind=workflow')).items
    const disk = JSON.parse(await readFile(join(server.home, 'workflows', row.info.file), 'utf8'))
    const adapter = disk.nodes.find((n) => n.id === 'adapter')
    assert.equal(adapter.card_scale, 1.05)
    assert.equal(adapter.card_width, 246)
    assert.equal(adapter.card_rows, 'all')
    assert.equal(disk.nodes.find((n) => n.id === 'dataset').y, 230)
    assert.deepEqual(adapter.params, { 'components.adapter': 'lora' })
    await page.locator('.close-page').click()
    await page.keyboard.press('Control+o')
    await page.locator('dialog.new-workflow .shelf-list').getByText(name, { exact: true }).dblclick()
    await page.locator('dialog.new-workflow').waitFor({ state: 'detached' })
    assert.equal(await value(rows), total)
    assert.equal(await value(scale), 105)
    assert.equal(await value(edge), 246)
    await page.getByRole('button', { name: '放大', exact: true }).click()
    await wait()
    const zoomed = await card.boundingBox()
    await drag(rows, 0, ((-38 * zoomed.width) / 246) * 4)
    assert.equal(await value(rows), total - 4)
    await assertWires()
    console.log('PASS saved workflow restores scale and all rows, drag follows viewport zoom')

    await size(1920, 1080)
    await page.getByTitle('适应视图 (F)').click()
    await wait()
    const train = page.locator('.block.train')
    const bottom = train.locator('.bottom')
    const surface = page.locator('.surface')
    const originalView = await surface.evaluate((el) => el.style.transform)
    await bottom.dblclick()
    const stageRect = await page.locator('.stage').boundingBox()
    const tall = await train.boundingBox()
    assert.equal(await value(bottom), Number(await bottom.getAttribute('aria-valuemax')))
    assert.ok(tall.y >= stageRect.y && tall.y + tall.height <= stageRect.y + stageRect.height)
    await bottom.dblclick()
    assert.equal(await value(bottom), 5)
    assert.equal(await surface.evaluate((el) => el.style.transform), originalView)
    console.log('PASS fit long settings list and restore previous view')

    await size(360, 670)
    await page.getByTitle('打开参数').click()
    const previous = await value(panel('inspector'))
    await drag(panel('inspector'), 20, 0)
    assert.ok((await value(panel('inspector'))) < previous)
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 360)
    await page.getByTitle('收起参数').click()
    await page.getByTitle('展开侧边栏').click()
    await drag(panel('menu'), 45, 0)
    assert.equal(await value(panel('menu')), defaults[0] + 45)
    console.log('PASS narrow overlay dividers')

    await size(1300, 760)
    await page.evaluate(() => {
      localStorage.setItem('lp.canvas.menu-width', '320')
      localStorage.setItem('lp.canvas.library-width', '420')
      localStorage.setItem('lp.canvas.inspector-width', '600')
    })
    await page.reload()
    await panel('inspector').waitFor()
    const clamped = await widths()
    const rect = await panel('inspector').boundingBox()
    const x = rect.x + 3,
      y = rect.y + rect.height / 2
    await drag(panel('inspector'), 65, 0, async () => {
      assert.ok((await widths())[2] < clamped[2])
      await page.mouse.move(x, y, { steps: 5 })
      await wait()
    })
    assert.deepEqual(await widths(), clamped)
    await size(1920)
    assert.deepEqual(await widths(), [320, 420, 600])
    console.log('PASS reversing a drag under tight limits preserves full-size preferences')
  },
  { showScrollbars: true },
)
