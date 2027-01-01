import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'

// Exercise live updates and a historical run without scheduling any work.
await withPage(async (page, server) => {
  const id = 'd'.repeat(32)
  let done = false
  const plan = { total_steps: 2600, total_epochs: 50, steps_per_epoch: 52, examples: 52, batches: 52 }
  const initial = {
    epoch: 4,
    step: 177,
    total_steps: 2600,
    total_epochs: 50,
    loss: 0.57420564,
    lr: 0.00008,
    it_per_sec: 0.58880738,
    eta_seconds: 4115.1,
    average_loss: 0.69284697,
    grad_norm: 1,
    total_update_seconds: 236.700971,
    elapsed_seconds: 256,
    images_per_sec: 0.58880738,
  }
  const final = {
    ...initial,
    epoch: 50,
    step: 2600,
    loss: 0.77550697,
    average_loss: 0.67388787,
    it_per_sec: 1.16932061,
    total_update_seconds: 2342.4985,
    elapsed_seconds: 2383.703,
    eta_seconds: 0,
  }
  await page.addInitScript(() => {
    window.EventSource = class extends EventTarget {
      constructor() {
        super()
        window.testFeed = this
      }
      close() {}
    }
  })
  await page.route('**/api/v1/runs**', async (route) => {
    assert.equal(route.request().method(), 'GET')
    const url = new URL(route.request().url())
    const time = Date.now() / 1000
    const progress = done ? final : initial
    const row = {
      id,
      created: time - 2400,
      updated: time,
      name: 'MOSS · DoRA',
      target: 'train',
      device: 'cuda',
      base_model: 'moss_image_base',
      adapter: 'lora',
      status: done ? 'succeeded' : 'running',
      stage: 'train',
      directory: '',
      seq: 1,
      error: '',
      activity: null,
      plan,
      workflow: 'test',
      start_step: 0,
      progress,
    }
    if (url.pathname.endsWith('/runs'))
      return route.fulfill({ json: { runs: [row], paused: false, total: 1, active: done ? 0 : 1 } })
    if (url.pathname.endsWith('/artifacts'))
      return route.fulfill({
        json: {
          samples: [],
          exports: [],
          checkpoints: [],
          issues: [],
          warnings: [],
          metrics: {},
          documents: [],
          integrity: 'pending',
        },
      })
    if (url.pathname.endsWith('/events'))
      return route.fulfill({
        json: {
          seq: 1,
          events: url.searchParams.has('markers') ? [] : [{ ...progress, time, seq: 1, event: 'progress' }],
        },
      })
    if (!url.pathname.endsWith('/' + id)) return route.continue()
    const result = done
      ? {
          step: 2600,
          status: 'completed',
          issues: [],
          warnings: [],
          exports: [],
          samples: [],
          checkpoints: [],
          metrics: {
            updated: 2600,
            update_seconds: 2342.4985,
            seconds: 2383.703,
            average_loss: 0.67388787,
          },
        }
      : null
    await route.fulfill({ json: { ...row, result } })
  })
  await page.evaluate(() => localStorage.setItem('lp.canvas.theme', 'dark'))
  await page.goto(server.url + '/?view=readouts#runs')
  const facts = page.locator('.run-body .facts')
  const button = (key) => facts.locator('[data-metric="' + key + '"]')
  const value = (key) => button(key).locator('b').innerText()
  await facts.waitFor()
  assert.equal(await value('speed'), '0.59 it/s')
  assert.equal(await value('loss'), '0.57421')
  assert.equal(await value('time'), '4分 16秒')
  await button('speed').click()
  await button('time').press('Enter')
  await button('loss').click()
  assert.equal(await value('speed'), '0.75 it/s')
  assert.equal(await value('loss'), '0.69285')
  assert.equal(await value('time'), '1时 12分 51秒')
  const update = {
    ...initial,
    event: 'progress',
    seq: 2,
    step: 178,
    it_per_sec: 0.59,
    total_update_seconds: 238.4,
    elapsed_seconds: 258,
    loss: 0.4971,
    average_loss: 0.691747,
    eta_seconds: 4105,
  }
  await page.evaluate(
    (row) => window.testFeed.onmessage({ data: JSON.stringify([{ ...row, time: Date.now() / 1000 }]) }),
    update,
  )
  await button('loss').getByText('0.69175').waitFor()
  assert.equal(await value('time'), '1时 12分 43秒')
  done = true
  await page.reload()
  await facts.waitFor()
  const expected = {
    speed: ['1.11 it/s', '1.17 it/s'],
    time: ['39分 44秒', '39分 2秒'],
    loss: ['0.67389', '0.77551'],
  }
  for (const [key, [a, b]] of Object.entries(expected)) {
    assert.equal(await value(key), a)
    await button(key).press('Space')
    assert.equal(await value(key), b)
  }
  await page.evaluate(() => {
    localStorage.setItem('lp.canvas.theme', 'light')
    localStorage.setItem('lp.canvas.language', 'en')
  })
  await page.reload()
  await facts.waitFor()
  assert.match(await button('loss').getAttribute('aria-label'), /Last loss.*Mean loss/i)
  for (const width of [1440, 1024, 990, 760, 540, 420]) {
    await page.setViewportSize({ width, height: 800 })
    const overflow = await facts.evaluate((el) =>
      [el, ...el.querySelectorAll('button,b')]
        .filter((n) => n.scrollWidth > n.clientWidth + 1)
        .map((n) => n.className),
    )
    assert.deepEqual(overflow, [], 'metrics overflow at width ' + width)
  }
  console.log('Live & history metric switches, preferences, keyboard, English and narrow screens passed.')
})
