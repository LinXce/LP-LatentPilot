import { build, preview } from 'vite'
import { mkdir, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { browser } from './chrome.mjs'
const root = resolve('tools/benchmark')
const config = {
  root,
  configFile: false,
  logLevel: 'error',
  build: { outDir: resolve('local/bench-build'), emptyOutDir: false },
}
await build(config)
const server = await preview({ ...config, preview: { host: '127.0.0.1', port: 0 } })
const chrome = await browser()
try {
  const results = []
  const times = Number(process.env.LP_REPEAT || 3)
  const order = []
  for (let repeat = 0; repeat < times; repeat++)
    for (const count of [12, 200, 600])
      for (const z of [1, 0.35]) {
        for (const mode of [
          'flow',
          'flow-cull',
          'react',
          'react-cull',
          'canvas',
          'visible-dom',
          ...(z < 1 ? ['visible-detail'] : []),
        ])
          order.push({ repeat, count, z, mode })
      }
  let seed = 999
  for (let i = order.length - 1; i > 0; i--) {
    seed = (1664525 * seed + 1013904223) >>> 0
    const j = seed % (i + 1)
    ;[order[i], order[j]] = [order[j], order[i]]
  }
  const warm = ['flow', 'flow-cull', 'react', 'react-cull', 'canvas', 'visible-dom'].map((mode) => ({
    repeat: -1,
    count: 200,
    z: 1,
    mode,
  }))
  for (const { count, z, mode, repeat } of [...warm, ...order]) {
    const page = await chrome.newPage({ viewport: { width: 1280, height: 800 } })
    page.on('pageerror', (e) => console.error(e))
    await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/')
    const session = await page.context().newCDPSession(page)
    await session.send('Performance.enable')
    const counters = async () =>
      Object.fromEntries(
        (await session.send('Performance.getMetrics')).metrics.map((m) => [m.name, m.value]),
      )
    await session.send('HeapProfiler.collectGarbage')
    const before = await counters()
    const record = await page.evaluate((args) => window.measure(...args), [count, mode, z])
    const after = await counters()
    await session.send('HeapProfiler.collectGarbage')
    const heap = await counters()
    record.heapKiB = Math.round((heap.JSHeapUsedSize - before.JSHeapUsedSize) / 1024)
    record.cpuMs = Math.round((after.TaskDuration - before.TaskDuration) * 1000)
    await page.evaluate(() => window.cleanup())
    console.log(
      record.count,
      record.z,
      record.mode,
      record.tiles,
      record.dom,
      record.init,
      record.median,
      record.p95,
      record.endView.join(','),
    )
    if (repeat >= 0) results.push({ ...record, repeat })
    await page.close()
  }
  await mkdir('local', { recursive: true })
  await writeFile(
    'local/bench.json',
    JSON.stringify({ browser: chrome.version(), times, results }, null, 2),
  )
} finally {
  await chrome.close()
  await server.close()
}
