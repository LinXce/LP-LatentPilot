// Repeatable measurements of the shipped file:// editor. No engine, existing
// browser profile, model, or training data is used. Timings are diagnostic,
// not CI thresholds. Run one browser at a time on an otherwise idle machine.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { browser } from './chrome.mjs'

const entry = pathToFileURL(resolve(process.env.LP_CANVAS_DIST || 'dist', 'index.html')).href
const repeats = Number(process.env.LP_REPEAT ?? 5)
const design = process.env.LP_DESIGN || 'classic'
assert.ok(Number.isInteger(repeats) && repeats >= 1 && repeats <= 20)
assert.ok(['classic', 'minimal'].includes(design))

function median(values) {
  values.sort((a, b) => a - b)
  const i = Math.floor(values.length / 2)
  return Math.round((values.length % 2 ? values[i] : (values[i] + values[i - 1]) / 2) * 10) / 10
}

async function scene(chrome, copies, zoom, crossing) {
  const page = await chrome.newPage({
    viewport: crossing ? { width: 1708, height: 935 } : { width: 1512, height: 930 },
    reducedMotion: 'no-preference',
    deviceScaleFactor: 1,
  })
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  page.setDefaultTimeout(6000)
  await page.addInitScript((design) => {
    localStorage.setItem('lp.canvas.design', design)
    localStorage.setItem('lp.canvas.language', 'zh-CN')
    localStorage.setItem('lp.canvas.theme', 'light')
  }, design)
  await page.goto(entry)
  const key = 'lp.canvas.workflow.v1'
  await page.waitForFunction((k) => !!localStorage.getItem(k), key)
  const count = await page.evaluate(
    ({ key, copies, zoom }) => {
      const source = JSON.parse(localStorage.getItem(key))
      const nodes = [],
        edges = []
      const columns = Math.ceil(Math.sqrt(copies))
      for (let i = 0; i < copies; i++) {
        const id = (key) => key + '_' + i
        nodes.push(
          ...source.nodes.map((n) => ({
            ...n,
            id: id(n.id),
            x: n.x + (i % columns) * 1520,
            y: n.y + Math.floor(i / columns) * 930,
          })),
        )
        edges.push(...source.edges.map((e) => ({ ...e, source: id(e.source), target: id(e.target) })))
      }
      localStorage.setItem(
        key,
        JSON.stringify({
          ...source,
          nodes,
          edges,
          view: { x: 32, y: 28, zoom },
          viewport: undefined,
          target: 'train_0',
        }),
      )
      return nodes.length
    },
    { key, copies, zoom },
  )
  await page.reload()
  await page.locator('[data-node="model_0"]').first().waitFor()
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(500)
  const session = await page.context().newCDPSession(page)
  await session.send('Performance.enable')
  const metrics = async () =>
    Object.fromEntries((await session.send('Performance.getMetrics')).metrics.map((m) => [m.name, m.value]))
  return { page, metrics, count, errors }
}

// Use genuine pointer capture for dragging and issue multiple motion events
// between paints. The endpoint check alone would miss a completely inert UI.
async function exercise({ kind, anchor }) {
  const stage = document.querySelector('.stage'),
    surface = stage.querySelector('.surface')
  const card = () => stage.querySelector('[data-node="model_0"]')
  const frame = () => new Promise(requestAnimationFrame)
  const box = stage.getBoundingClientRect()
  const start = card()?.style.cssText
  const origin = new DOMMatrix(surface.style.transform)
  const read = stage.getBoundingClientRect
  let bounds = 0,
    changed = false,
    details = false
  stage.getBoundingClientRect = function () {
    bounds++
    return read.call(this)
  }
  const crossing = kind === 'cross'
  const frames = crossing ? 51 : 32
  const events = crossing ? 1 : 4
  const intervals = []
  try {
    let last = await frame()
    for (let i = 0; i < frames; i++) {
      for (let j = 0; j < events; j++) {
        const n = i * events + j
        const direction = n % 8 < 4 ? 1 : -1
        if (kind === 'idle' || kind === 'drag') {
          const phase = ((n + 1) * 2 * Math.PI) / (frames * events)
          stage.dispatchEvent(
            new PointerEvent('pointermove', {
              bubbles: true,
              cancelable: true,
              pointerId: 1,
              pointerType: 'mouse',
              isPrimary: true,
              buttons: kind === 'drag' ? 1 : 0,
              clientX: anchor.x + 52 * Math.sin(phase),
              clientY: anchor.y + 11 * (1 - Math.cos(phase)),
            }),
          )
        } else {
          const deltaY = crossing
            ? i < 13
              ? -38
              : i >= 23 && i < 36
                ? 38
                : 0
            : kind === 'zoom'
              ? direction * 7
              : 0
          if (!crossing || deltaY)
            stage.dispatchEvent(
              new WheelEvent('wheel', {
                bubbles: true,
                cancelable: true,
                deltaX: kind === 'pan' ? direction * 5 : 0,
                deltaY,
                clientX: box.x + box.width * (crossing ? 0.52 : 0.5),
                clientY: box.y + box.height * (crossing ? 0.44 : 0.5),
              }),
            )
        }
        await Promise.resolve()
      }
      const now = await frame()
      intervals.push(now - last)
      last = now
      if (i === 6) {
        const view = new DOMMatrix(surface.style.transform)
        changed =
          kind === 'drag' ? card()?.style.cssText !== start : view.e !== origin.e || view.a !== origin.a
      }
      if (crossing && i === 18) {
        const cards = stage.querySelectorAll('.block:not(.folded)')
        details =
          cards.length > 0 && [...cards].every((el) => el.querySelector('.card-detail:not([inert])'))
      }
    }
    await frame()
    const end = new DOMMatrix(surface.style.transform)
    const drift = Math.max(
      Math.abs(origin.a - end.a),
      Math.abs(origin.e - end.e),
      Math.abs(origin.f - end.f),
    )
    return {
      bounds,
      changed,
      details,
      drift,
      max: Math.max(...intervals),
      slow: intervals.filter((t) => t > 25).length,
    }
  } finally {
    delete stage.getBoundingClientRect
  }
}

async function measure(chrome, copies, zoom, crossing = false) {
  const { page, metrics, count, errors } = await scene(chrome, copies, zoom, crossing)
  const card = page.locator('[data-node="model_0"]').first()
  const rect = await card.boundingBox()
  const anchor = { x: rect.x + rect.width * 0.36, y: rect.y + rect.height * 0.08 }
  for (const kind of crossing ? ['cross'] : ['idle', 'pan', 'zoom', 'drag']) {
    const samples = []
    for (let repeat = -1; repeat < repeats; repeat++) {
      if (kind === 'drag') {
        await page.mouse.move(anchor.x, anchor.y)
        await page.mouse.down()
      }
      const before = await metrics()
      const run = await page.evaluate(exercise, { kind, anchor })
      const after = await metrics()
      if (kind === 'drag') await page.mouse.up()
      assert.equal(run.changed, kind !== 'idle', kind + ' movement')
      if (crossing) assert.ok(run.details, 'All visible nodes must expand')
      assert.ok(run.drift < 0.01, kind + ' viewport drift')
      const end = await card.boundingBox()
      assert.ok(Math.hypot(end.x - rect.x, end.y - rect.y) < 1.5, kind + ' node drift')
      if (repeat >= 0)
        samples.push({
          taskMs: (after.TaskDuration - before.TaskDuration) * 1000,
          styleMs: (after.RecalcStyleDuration - before.RecalcStyleDuration) * 1000,
          layouts: after.LayoutCount - before.LayoutCount,
          bounds: run.bounds,
          slowFrames: run.slow,
          longestFrameMs: run.max,
        })
      if (kind === 'drag' || kind === 'zoom') await page.waitForTimeout(180)
    }
    const result = Object.fromEntries(
      Object.keys(samples[0]).map((key) => [key, median(samples.map((s) => s[key]))]),
    )
    console.log(JSON.stringify({ count, zoom, kind, ...result }))
  }
  assert.deepEqual(errors, [])
  await page.close()
}

const chrome = await browser({ software: true })
try {
  console.log(JSON.stringify({ browser: chrome.version(), design, repeats, software: true }))
  for (const [copies, zoom] of [
    [1, 0.6],
    [32, 0.36],
    [100, 0.164],
  ])
    await measure(chrome, copies, zoom)
  for (const copies of [32, 100]) await measure(chrome, copies, 0.27, true)
} finally {
  await chrome.close()
}
