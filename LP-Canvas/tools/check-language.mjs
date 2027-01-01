// Use the real service catalog and local UI. Only /monitor gets a synthetic
// progress response, so switching languages never queues work or needs a model.
import assert from 'node:assert/strict'
import { cp, mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises'
import { basename, dirname, resolve } from 'node:path'
import { withPage } from './with-engine.mjs'

await withPage(async (page, server) => {
  const key = 'lp.canvas.workflow.v1'
  const button = (label) => page.getByRole('button', { name: label, exact: true })
  const locale = async (view, lang) => view.locator('html[lang="' + lang + '"]').waitFor()
  const output = page.locator('.block[data-node=output] input[type=text]')
  const draft = () => page.evaluate((k) => JSON.parse(localStorage.getItem(k)), key)
  const errors = []
  const forbidden = []
  page.context().on('request', (req) => {
    if (req.method() === 'POST' && /\/api\/v1\/(checks|runs|queue)(?:[/?]|$)/.test(req.url())) {
      forbidden.push(req.url())
    }
  })
  await locale(page, 'zh-CN')
  const userName = '训练任务-夏'
  await output.fill(userName)
  await output.press('Tab')
  await page.waitForFunction(
    ([key, name]) =>
      JSON.parse(localStorage.getItem(key))?.nodes.some((n) => n.params['output.name'] === name),
    [key, userName],
  )
  const before = await draft()
  await page.keyboard.press('Control+,')
  await button('English').click()
  await locale(page, 'en')
  assert.equal(await button('English').getAttribute('aria-pressed'), 'true')
  await button('Dark').click()
  await button('Minimal').click()
  await page.keyboard.press('Escape')
  await button('Preflight').waitFor()
  await button('Dataset processing').waitFor()
  assert.equal(await output.inputValue(), userName)
  assert.match(await output.getAttribute('aria-label'), /Output name/)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await locale(page, 'en')
  assert.equal(await output.inputValue(), userName)
  assert.deepEqual(await draft(), before)
  console.log('PASS live switch and reload preserve the original draft and user edits')

  const monitor = await page.context().newPage()
  monitor.setDefaultTimeout(6000)
  monitor.on('pageerror', (e) => errors.push(e))
  let event = { event: 'sample_progress', iteration: 3, iterations: 10 }
  await monitor.route('**/api/v1/monitor*', (route) =>
    route.fulfill({
      json: {
        active: 1,
        queued: 0,
        paused: false,
        closing: false,
        run: {
          name: userName,
          base_model: 'moss_image_base',
          adapter: 'lora',
          status: 'running',
          stage: 'train',
          start_step: 0,
          activity: event,
          plan: { total_steps: 120, total_epochs: 6 },
          progress: { step: 37, epoch: 2, loss: 0.54, it_per_sec: 1.25, eta_seconds: 65 },
        },
      },
    }),
  )
  await monitor.goto(server.url + '/monitor.html')
  await locale(monitor, 'en')
  await monitor.getByText('Sampling · 3 / 10', { exact: true }).waitFor()
  const metrics = async () => {
    for (const [id, expected] of Object.entries({
      name: userName,
      step: '37',
      steps: '120',
      epoch: '2 / 6',
      speed: '1.25 it/s',
    }))
      assert.equal(await monitor.locator('#' + id).textContent(), expected)
  }
  await metrics()
  await page.keyboard.press('Control+,')
  await button('简体中文').click()
  await locale(monitor, 'zh-CN')
  await monitor.getByText('采样 3 / 10', { exact: true }).waitFor()
  await metrics()
  event = null
  await monitor.locator('#refresh').click()
  await monitor.getByText('训练中', { exact: true }).waitFor()
  await button('English').click()
  await locale(monitor, 'en')
  await monitor.getByText('Training', { exact: true }).waitFor()
  await metrics()
  assert.equal(await monitor.locator('#eta').textContent(), '1m 5s')
  await monitor.close()
  assert.deepEqual(await draft(), before)
  console.log('PASS shared locale across browser tabs, localized monitor and unchanged metrics')

  // The app must remain usable when the browser blocks access to localStorage.
  const temporary = await page.context().newPage()
  temporary.setDefaultTimeout(6000)
  temporary.on('pageerror', (e) => errors.push(e))
  await temporary.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {
      get() {
        throw new DOMException('Denied', 'SecurityError')
      },
    })
  })
  await temporary.goto(server.url)
  await temporary.locator('.connection i.lit').waitFor()
  await locale(temporary, 'zh-CN')
  await temporary.keyboard.press('Control+,')
  await temporary.getByRole('button', { name: 'English', exact: true }).click()
  await locale(temporary, 'en')
  await temporary.reload()
  await temporary.locator('.connection i.lit').waitFor()
  await locale(temporary, 'zh-CN')
  await temporary.close()
  assert.deepEqual(errors, [])
  assert.deepEqual(forbidden, [])
  console.log('PASS temporary language when storage is blocked, no checks or jobs submitted')

  // Explicitly check the unconfigured workflow. No model or GPU is needed.
  await page.keyboard.press('Escape')
  await button('Preflight').click()
  await page.locator('.check-tag.failed').waitFor()
  const tip = page.locator('.recovery-tip')
  await tip.waitFor()
  assert.doesNotMatch(await tip.innerText(), /\p{Script=Han}/u)
  assert.equal(
    forbidden.some((url) => /\/api\/v1\/(runs|queue)/.test(url)),
    false,
  )
  assert.deepEqual(errors, [])
  console.log('PASS English preflight failure and recovery advice, no jobs submitted')
})

// A private installation, not the current user's suite. Exercise the actual
// HTML served on first launch and precedence of an explicit editor preference.
const local = await realpath('local')
const suite = await mkdtemp(resolve(local, 'qa-lang-'))
try {
  const canvas = resolve(suite, 'LP-Canvas/dist')
  await cp(resolve(process.env.LP_CANVAS_DIST || 'dist'), canvas, { recursive: true })
  await mkdir(resolve(suite, 'LP-Trainer'))
  await writeFile(resolve(suite, 'LP-Trainer/pyproject.toml'), '')
  await mkdir(resolve(suite, 'local'))
  await writeFile(resolve(suite, 'local/setup-language.json'), '{"locale":"en"}')
  await withPage(
    async (page, server) => {
      await page.locator('html[lang="en"]').waitFor()
      await page.getByRole('button', { name: 'Preflight', exact: true }).waitFor()
      const monitor = await page.context().newPage()
      await monitor.goto(server.url + '/monitor.html')
      await monitor.locator('html[lang="en"]').waitFor()
      await page.keyboard.press('Control+,')
      await page.getByRole('button', { name: '简体中文', exact: true }).click()
      await monitor.locator('html[lang="zh-CN"]').waitFor()
      await page.reload()
      await page.locator('.connection i.lit').waitFor()
      await page.locator('html[lang="zh-CN"]').waitFor()
      await page.getByRole('button', { name: '预检', exact: true }).waitFor()
      await monitor.close()
      console.log('PASS installer language on first launch, explicit user preference after restart')
    },
    { home: resolve(suite, 'home'), canvas },
  )
} finally {
  const target = await realpath(suite)
  assert.equal(dirname(target), local)
  assert.equal(basename(target), basename(suite))
  assert.match(basename(target), /^qa-lang-[A-Za-z0-9]{6}$/)
  await rm(target, { recursive: true, force: true, maxRetries: 3 })
}
