// Measure a production build, independent of the isolated rendering prototypes.
// The API handshake is real. Only /runs under the synthetic load test is simulated.
import { withPage } from './with-engine.mjs'
import { writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
const rows = []
const design = process.env.LP_DESIGN || 'classic'
assert.ok(['classic', 'minimal'].includes(design), 'Expected LP_DESIGN=classic or minimal')
const denseOnly = !!process.env.LP_DENSE_ONLY
const stress = denseOnly || !!process.env.LP_STRESS
const ratio = Number(process.env.LP_DPR || 1)
assert.ok(Number.isFinite(ratio) && ratio >= 1 && ratio <= 3)
const repeats = Number(process.env.LP_REPEAT || 3)
await withPage(
  async (page, server, chrome) => {
    const key = 'lp.canvas.workflow.v1'
    await page.evaluate((style) => localStorage.setItem('lp.canvas.design', style), design)
    await page.waitForTimeout(600)
    const original = await page.evaluate((k) => JSON.parse(localStorage.getItem(k)), key)
    const run = {
      name: '合成事件测试',
      id: 'qa',
      workflow: original.id,
      target: 'train-0',
      created: 1,
      updated: 1,
      device: 'cpu',
      base_model: 'moss_image_base',
      adapter: 'lora',
      seq: 0,
      status: 'running',
      stage: 'train',
      plan: { steps_per_epoch: 100, total_steps: 10000, total_epochs: 100 },
      progress: null,
    }
    const api = server.url + '/api/v1'
    await page.route(api + '/runs**', (r) => {
      const u = new URL(r.request().url())
      const result = u.pathname.endsWith('/runs')
        ? { total: 1, paused: false, runs: [run] }
        : u.pathname.endsWith('/events')
          ? { seq: 0, events: [] }
          : u.pathname.endsWith('/artifacts')
            ? { samples: [], checkpoints: [], exports: [], issues: [], warnings: [] }
            : run
      return r.fulfill({ json: result })
    })
    await page.addInitScript(() => {
      window.EventSource = class extends EventTarget {
        constructor() {
          super()
          window.receiver = this
        }
        close() {}
      }
      new MutationObserver((_, obs) => {
        if (document.querySelector('.stage [data-node]')) {
          obs.disconnect()
          requestAnimationFrame(() => requestAnimationFrame(() => (window.canvasReady = performance.now())))
        }
      }).observe(document, { childList: true, subtree: true })
    })
    const cdp = await page.context().newCDPSession(page)
    await cdp.send('Performance.enable')
    await page.exposeFunction('mainThreadTime', async () => {
      const { metrics } = await cdp.send('Performance.getMetrics')
      return metrics.find((counter) => counter.name === 'TaskDuration').value * 1000
    })
    // Restore once per new document, even if the old page saved its own draft on pagehide.
    await page.addInitScript((k) => localStorage.setItem(k, sessionStorage.getItem('fixture')), key)
    for (let trial = 0; trial < repeats; trial++)
      for (const count of stress ? [600, 1000] : [12, 200, 600])
        for (const zoom of stress ? [0.14, 0.35] : [1, 0.35]) {
          if (denseOnly && (count !== 1000 || zoom !== 0.14)) continue
          await page.evaluate(
            ({ original, count, zoom, k }) => {
              const nodes = [],
                edges = []
              for (let j = 0; nodes.length < count; j++) {
                const next = original.nodes.slice(0, count - nodes.length)
                nodes.push(
                  ...next.map((n) => ({
                    ...n,
                    x: n.x + (j % 8) * 1020,
                    y: n.y + Math.floor(j / 8) * 738,
                    id: n.id + '-' + j,
                  })),
                )
                edges.push(
                  ...original.edges
                    .filter(
                      (e) => next.some((v) => v.id === e.target) && next.some((v) => v.id === e.source),
                    )
                    .map((e) => ({ ...e, source: e.source + '-' + j, target: e.target + '-' + j })),
                )
              }
              localStorage.setItem(
                k,
                JSON.stringify({
                  ...original,
                  nodes,
                  edges,
                  viewport: undefined,
                  view: { x: 45, y: 30, zoom },
                  target: 'train-0',
                }),
              )
            },
            { original, count, zoom, k: key },
          )
          await page.evaluate((k) => {
            sessionStorage.setItem('fixture', localStorage.getItem(k))
          }, key)
          await page.reload()
          await page.locator(`html[data-design="${design}"]`).waitFor()
          await page.waitForFunction(() => window.canvasReady)
          // A closed queue requests counts only. It must not start an event
          // stream merely to make this benchmark ready.
          await page.locator('.panel-toggle').click()
          await page.waitForFunction(() => typeof window.receiver?.onmessage === 'function')
          await page.locator('.facts').waitFor()
          const result = await page.evaluate(async () => {
            const tick = () => new Promise((resolve) => requestAnimationFrame(resolve))
            const stage = document.querySelector('.stage')
            await tick()
            await tick()
            const cards = stage.querySelectorAll('.block,.tiny-hit').length
            const elements = stage.querySelectorAll('*').length
            const raster = stage.querySelector('canvas.raster')
            const bitmapPixels = raster ? raster.width * raster.height : 0
            const intervals = []
            const translation = () =>
              new DOMMatrix(getComputedStyle(stage.querySelector('.surface')).transform)
            const baseline = translation()
            const beforePan = await window.mainThreadTime()
            let last = performance.now()
            for (let i = 0; i < 70; i++) {
              stage.dispatchEvent(
                new WheelEvent('wheel', {
                  bubbles: true,
                  cancelable: true,
                  deltaX: 4,
                  deltaY: 1,
                  shiftKey: true,
                }),
              )
              await tick()
              const now = performance.now()
              if (i >= 10) intervals.push(now - last)
              last = now
            }
            await tick()
            const afterPan = await window.mainThreadTime()
            const moved = translation()
            if (Math.abs(moved.e - baseline.e + 280) > 0.1 || Math.abs(moved.f - baseline.f + 70) > 0.1)
              throw Error('unexpected pan distance')
            const shifts = []
            const head = [...stage.querySelectorAll('.block header strong,.tiny-hit')].find((el) => {
              const b = el.getBoundingClientRect(),
                s = stage.getBoundingClientRect()
              return b.x > s.x + 30 && b.y > s.y + 15 && b.bottom < s.bottom - 40
            })
            if (!head) throw Error('missing draggable header')
            const pos = head.getBoundingClientRect()
            const trigger = (type, i) =>
              head.dispatchEvent(
                new PointerEvent(type, {
                  bubbles: true,
                  clientX: pos.x + i * 0.9,
                  clientY: pos.y + i * 0.8,
                  pointerId: 1,
                }),
              )
            // Synthetic move events follow the same stage path. The mouse pointer is already active in Chromium.
            const beforeDrag = await window.mainThreadTime()
            trigger('pointerdown', 0)
            last = performance.now()
            for (let i = 0; i < 45; i++) {
              trigger('pointermove', i + 5)
              await tick()
              if (i >= 5) shifts.push(performance.now() - last)
              last = performance.now()
            }
            trigger('pointerup', 50)
            await tick()
            await tick()
            if (Math.abs(head.getBoundingClientRect().x - pos.x) < 25)
              throw Error('drag did not change position')
            const afterDrag = await window.mainThreadTime()
            shifts.sort((a, b) => a - b)
            let changes = 0,
              edited = 0
            const watch = new MutationObserver((rows) => (changes += rows.length))
            watch.observe(stage, { childList: true, subtree: true, attributes: true, characterData: true })
            const monitor = new MutationObserver((rows) => (edited += rows.length))
            monitor.observe(document.querySelector('.facts'), {
              childList: true,
              subtree: true,
              characterData: true,
            })
            const beforeEvents = await window.mainThreadTime()
            const t0 = performance.now()
            for (let i = 1; i <= 200; i++) {
              const row = {
                event: 'progress',
                stage: 'train',
                seq: i,
                time: Date.now() / 1000,
                step: i,
                total_steps: 10000,
                loss: 1 / i,
                lr: 1e-4,
                epoch: Math.ceil(i / 100),
                it_per_sec: 2,
                eta_seconds: 5000 - i,
              }
              window.receiver.onmessage({ data: JSON.stringify([row]) })
              if (i % 4 === 0) await tick()
            }
            await tick()
            watch.disconnect()
            monitor.disconnect()
            const elapsed = Math.round(performance.now() - t0)
            const afterEvents = await window.mainThreadTime()
            const bounds = stage.getBoundingClientRect()
            const x = bounds.x + bounds.width / 2,
              y = bounds.y + bounds.height / 2
            const startZoom = translation().a
            const zooms = []
            const beforeZoom = await window.mainThreadTime()
            last = performance.now()
            for (let i = 0; i < 40; i++) {
              stage.dispatchEvent(
                new WheelEvent('wheel', {
                  bubbles: true,
                  cancelable: true,
                  clientX: x,
                  clientY: y,
                  deltaY: i < 20 ? -15 : 15,
                }),
              )
              await tick()
              zooms.push(performance.now() - last)
              last = performance.now()
              if (i === 19 && translation().a < startZoom * 1.75) throw Error('zoom in failed')
            }
            await tick()
            const afterZoom = await window.mainThreadTime()
            if (Math.abs(translation().a - startZoom) > 0.0001) throw Error('zoom did not return to start')
            zooms.sort((a, b) => a - b)
            intervals.sort((a, b) => a - b)
            return {
              init: Math.round(window.canvasReady),
              cards,
              elements,
              bitmapPixels,
              median: +intervals[30].toFixed(2),
              p95: +intervals[56].toFixed(2),
              drag95: +shifts[37].toFixed(2),
              zoom95: +zooms[37].toFixed(2),
              zoomTask: +(afterZoom - beforeZoom).toFixed(2),
              ratio: devicePixelRatio,
              graphChanges: changes,
              metricsChanges: edited,
              elapsed,
              panTask: +(afterPan - beforePan).toFixed(2),
              dragTask: +(afterDrag - beforeDrag).toFixed(2),
              eventTask: +(afterEvents - beforeEvents).toFixed(2),
              facts: document.querySelector('.facts').innerText,
            }
          })
          assert.equal(result.ratio, ratio)
          assert.match(result.facts, /200 \/ 10000/)
          assert.equal(result.graphChanges, 0)
          assert.ok(result.metricsChanges > 0)
          delete result.facts
          console.log(trial, count, zoom, JSON.stringify(result))
          rows.push({ trial, count, zoom, ...result })
        }
    await writeFile(
      'local/' + (process.env.LP_LABEL || 'editor-performance') + '.json',
      JSON.stringify({ chrome: chrome.version(), design, rows }, null, 2),
    )
  },
  { deviceScaleFactor: ratio },
)
