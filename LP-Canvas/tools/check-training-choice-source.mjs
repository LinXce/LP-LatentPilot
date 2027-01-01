import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
import { trainingTemplate, preset } from '../src/flow/trainingTemplates.ts'

import { resolve } from 'node:path'
await withPage(async (page) => {
  const button = (name, root = page) => root.getByRole('button', { name, exact: true })
  const dialog = page.locator('dialog.training-choices')
  const form = page.locator('dialog.prepare')
  const flow = trainingTemplate('moss_image_base').create()
  const source = preset()
  const title = '测试同目录参数 · 一条非常长的历史训练' + 'MOSS'.repeat(15)
  const facts = {
    base: 'moss_image_base',
    adapter: 'lora',
    target: flow.target,
    machine: { name: 'NVIDIA RTX 5080', total_mib: 16303 },
    budget_mib: 16303,
    formats: { 'FP8 E4M3': 252 },
    depth: 42,
    optimizer: 'muon',
    values: {
      'training.precision': 'bf16',
      'runtime.compute_mode': 'fast_bf16',
      'runtime.base_storage': 'native',
    },
    reasons: ['文件含非 INT8 编码投影，保留原编码，使用 BF16 计算。'],
    previous: { id: 'original', name: title, steps: 600, optimizer: 'muon' },
  }
  const recent = { ...facts.previous, created: 1780000000, rank: 48, alpha: 96, lr: 0.00023 }
  facts.matches = [
    recent,
    {
      ...recent,
      id: 'favorite',
      created: 1770000000,
      starred: true,
      lr: 0.00042,
      steps: 360,
      snapshot_digest: 'a'.repeat(64),
    },
    { ...recent, id: 'missing', created: 1760000000 },
  ]
  const config = {
    lora: { rank: 48, alpha: 96, targets: 'attention', blocks: [5, 6, 7, 8, 9, 10, 11, 12] },
    training: {
      optimizer: 'muon',
      learning_rate: 0.00023,
      schedule: 'constant',
      warmup_steps: 0,
      warmup_ratio: 0.05,
      max_steps: 80,
      max_epochs: 0,
      gradient_accumulation_steps: 2,
      batch_size: 2,
    },
  }
  let headers = 0,
    history = 0,
    submissions = 0
  await page.route('**/api/v1/training/choices', (route) => {
    headers++
    return route.fulfill({ json: facts })
  })
  await page.route('**/api/v1/runs/original/snapshot', (route) => {
    history++
    return route.fulfill({ json: { flow: source, config, target: 'train' } })
  })
  await page.route('**/api/v1/runs/favorite/snapshot', (route) => {
    history++
    const prior = { ...config, training: { ...config.training, learning_rate: 0.00042 } }
    return route.fulfill({ json: { flow: source, config: prior, target: 'train' } })
  })
  await page.route('**/api/v1/runs/missing/snapshot', (route) =>
    route.fulfill({ status: 404, json: { message: '已删除' } }),
  )
  page.on('request', (req) => {
    if (req.method() === 'POST' && req.url().endsWith('/runs')) submissions++
  })
  await page.evaluate((w) => localStorage.setItem('lp.canvas.workflow.v1', JSON.stringify(w)), flow)
  await page.reload()
  await page.locator('.connection i.lit').waitFor()
  await button('训练准备').first().click()
  await button('自动选参', form).click()
  await dialog.locator('.basis').waitFor()
  assert.equal(headers, 1)
  assert.equal(history, 0)
  const accelerate = dialog.getByRole('checkbox', { name: '计算与底模存储' })
  assert.equal(await accelerate.isChecked(), false)
  await button('同目录历史', dialog).click()
  await dialog.locator('.basis').waitFor()
  assert.equal(history, 1)
  assert.equal(headers, 1)
  assert.match(await dialog.innerText(), /0.00023/)
  const chooser = dialog.getByLabel('选择历史配置')
  assert.equal(await chooser.inputValue(), 'original')
  assert.match(await chooser.locator('option').first().textContent(), /^★/)
  await chooser.selectOption('missing')
  await dialog.locator('.setup-warning').waitFor()
  assert.equal(await button('应用所选', dialog).isEnabled(), false)
  const response = Promise.withResolvers()
  const waiting = Promise.withResolvers()
  await page.route(
    '**/api/v1/runs/original/snapshot',
    async (route) => {
      waiting.resolve()
      await response.promise
      try {
        await route.fulfill({ json: { flow: source, config, target: 'train' } })
      } catch {}
    },
    { times: 1 },
  )
  await chooser.selectOption('original')
  await waiting.promise
  await chooser.selectOption('favorite')
  await dialog.locator('.basis').waitFor()
  response.resolve()
  assert.equal(headers, 1)
  assert.equal(history, 2)
  assert.match(await dialog.locator('.reference').innerText(), /Alpha 96/)
  assert.match(
    await dialog
      .locator('.diff')
      .allInnerTexts()
      .then((list) => list.join(' ')),
    /0.00042/,
  )
  for (const width of [320, 1024]) {
    await page.setViewportSize({ width, height: 915 })
    const overflow = await dialog.evaluate((el) =>
      Array.from(el.querySelectorAll('.modal-content,.choice-tool,.diff,.basis,footer'))
        .filter((e) => e.scrollWidth > e.clientWidth + 1)
        .map((e) => e.className + ' ' + e.scrollWidth + '>' + e.clientWidth),
    )
    assert.deepEqual(overflow, [], String(width) + 'px ' + overflow.join(','))
    if (process.env.LP_LIGHT_TEST)
      await dialog.screenshot({
        path: resolve(process.env.LP_LIGHT_TEST, 'choice-history-' + width + '.png'),
      })
  }
  assert.equal(await dialog.getByRole('checkbox', { name: '批次与梯度累积' }).isChecked(), false)
  assert.equal(await dialog.getByRole('checkbox', { name: '训练时长' }).isChecked(), false)
  assert.equal(await chooser.inputValue(), 'favorite')
  assert.match(await dialog.locator('.basis').innerText(), /360 步/)
  assert.doesNotMatch(await dialog.locator('.basis').innerText(), /0.00023/)
  assert.equal(await dialog.getByRole('checkbox', { name: 'Rank 与 Alpha' }).isChecked(), false)
  await page.route(
    '**/api/v1/runs/favorite/snapshot?digest_only=true',
    (route) => route.fulfill({ status: 404, json: { error: { message: '找不到快照' } } }),
    { times: 1 },
  )
  await dialog.getByRole('checkbox', { name: 'Rank 与 Alpha' }).check()
  await button('应用所选', dialog).click()
  await dialog.getByText(/这条历史记录已删除/).waitFor()
  assert.equal(await button('应用所选', dialog).isEnabled(), false)
  assert.equal(submissions, 0)
  await button('按底模', dialog).click()
  await accelerate.check()
  await button('应用所选', dialog).click()
  await form.waitFor()
  assert.equal(submissions, 0)
  // Refresh is allowed to outlive a closed view but never edit a draft.
  await button('自动选参', form).click()
  await dialog.locator('.basis').waitFor()
  const delayed = Promise.withResolvers()
  const started = Promise.withResolvers()
  await page.route(
    '**/api/v1/training/choices',
    async (route) => {
      started.resolve()
      await delayed.promise
      try {
        await route.fulfill({ json: { ...facts, target: 'other' } })
      } catch {}
    },
    { times: 1 },
  )
  await button('重新选参', dialog).click()
  await started.promise
  await button('返回训练准备', dialog).click()
  await form.waitFor()
  delayed.resolve()
  await button('自动选参', form).click()
  await dialog.locator('.basis').waitFor()
  assert.equal(await dialog.locator('.setup-warning').count(), 0)
  assert.equal(await dialog.getByRole('checkbox', { name: '计算与底模存储' }).count(), 0)
  assert.equal(submissions, 0)
  console.log(
    'PASS optional history source, favorites, missing history, stale reply, FP8 override, narrow title, aborted refresh',
  )
})
