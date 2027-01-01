import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { createServer } from 'node:net'
import { resolve } from 'node:path'
import { mkdir, mkdtemp } from 'node:fs/promises'
import { browser } from './chrome.mjs'

export async function localPort() {
  const socket = createServer()
  socket.listen(0, '127.0.0.1')
  await once(socket, 'listening')
  const port = socket.address().port
  await new Promise((done) => socket.close(done))
  return port
}
export async function engine(opts = {}) {
  const port = opts.port || (await localPort())
  await mkdir('local', { recursive: true })
  const home = opts.home || (await mkdtemp(resolve('local', 'test-')))
  const python = process.env.LP_PYTHON
  if (!python) throw Error('Set LP_PYTHON to an interpreter with lp-trainer[service] installed')
  const url = 'http://127.0.0.1:' + port
  const cmd = spawn(
    python,
    [
      '-I',
      '-B',
      '-X',
      'utf8',
      '-m',
      'lp_trainer',
      'serve',
      '--no-picker',
      '--home',
      home,
      '--port',
      String(port),
      ...(opts.apiOnly ? [] : ['--canvas', resolve(opts.canvas || process.env.LP_CANVAS_DIST || 'dist')]),
      ...(opts.args ?? []),
    ],
    {
      stdio: ['ignore', 'inherit', 'inherit'],
      windowsHide: true,
      env: {
        ...process.env,
        HF_HUB_OFFLINE: '1',
        TRANSFORMERS_OFFLINE: '1',
        HF_HUB_DISABLE_TELEMETRY: '1',
        OMP_NUM_THREADS: '4',
      },
    },
  )
  const stop = async () => {
    if (cmd.exitCode === null && cmd.signalCode === null) {
      cmd.kill()
      await once(cmd, 'exit')
    }
  }
  try {
    for (let i = 0; i < 220; i++) {
      if (cmd.exitCode !== null) throw Error('Engine failed ' + cmd.exitCode)
      try {
        if ((await fetch(url + '/')).ok) return { url, cmd, home, stop, port }
      } catch {}
      await new Promise((done) => setTimeout(done, 100))
    }
    throw Error('Engine start timeout')
  } catch (e) {
    await stop()
    throw e
  }
}
export async function withPage(test, opts = {}) {
  const api = await engine(opts),
    errors = []
  let chrome
  try {
    chrome = await browser({ showScrollbars: opts.showScrollbars })
    const context = await chrome.newContext({
      viewport: { width: 1440, height: 900 },
      deviceScaleFactor: opts.deviceScaleFactor ?? 1,
      reducedMotion: 'reduce',
      acceptDownloads: true,
    })
    const page = await context.newPage()
    page.on('pageerror', (e) => {
      errors.push(e)
      console.error('pageerror', e)
    })
    page.on('console', (m) => {
      if (m.type() === 'error') console.error('console', m.text().slice(0, 260))
    })
    page.setDefaultTimeout(8000)
    await page.goto(api.url)
    await page.locator('.connection i.lit').waitFor()
    await test(page, api, chrome)
    if (errors.length) throw errors[0]
  } catch (e) {
    if (chrome)
      await chrome
        .contexts()[0]
        ?.pages()[0]
        ?.screenshot({ path: 'local/failure.png' })
        .catch(() => {})
    throw e
  } finally {
    await chrome?.close()
    await api.stop()
  }
}
