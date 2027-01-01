import assert from 'node:assert/strict'
import { rename } from 'node:fs/promises'
import { relative, resolve } from 'node:path'
import { execFileSync } from 'node:child_process'
import { fixture, http, waitUntil, submitNative } from './flows.mjs'
import { withPage } from './with-engine.mjs'
const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name) => page.getByRole('button', { name, exact: true })
  await submitNative(
    page,
    opts.native
      .replace('max_steps = 4', 'max_steps = 5000')
      .replace(
        'save_every = 2',
        'save_every = 0\ncheckpoint_every = 1\ncheckpoint_keep = 2\ncheckpoint_minutes = 10\ncheckpoint_reserve_gib = 0.05',
      ),
  )
  const id = await page.locator('.run-body').getAttribute('data-current')
  const path = '/runs/' + id
  await waitUntil(async () => (await api(path)).progress?.step > 3)
  await api(path + '/control', { action: 'stop' })
  await page.locator('.run-body[data-status=stopped]').waitFor({ timeout: 60000 })
  const original = await api(path + '/snapshot')
  assert.equal(original.config.training.checkpoint_keep, 2)
  assert.equal(original.config.training.checkpoint_minutes, 10)
  assert.equal(original.config.training.checkpoint_reserve_gib, 0.05)
  const stopped = await api(path)
  assert.ok(stopped.result.retired_count > 0)
  const points = stopped.result.checkpoints
  const newest = points.at(-1),
    fallback = points.at(-2)
  const state = resolve(stopped.directory, newest.path, 'state.json')
  assert.ok(relative(opts.home, state).replaceAll('\\', '/').startsWith('output/'))
  await rename(state, state + '.hidden')
  try {
    const info = await api(path + '/recovery')
    assert.deepEqual(info.resume_check, { id: fallback.id, step: fallback.step, skipped: [newest.step] })
  } finally {
    await rename(state + '.hidden', state)
  }
  await button('日志').click()
  await button('恢复建议').waitFor()
  await button('指标').click()
  await button('恢复建议').click()
  const dialog = page.getByRole('dialog', { name: '恢复建议' })
  await dialog.getByText(/步续训/).waitFor()
  assert.ok(await dialog.getByRole('radio').first().isChecked())
  await dialog.getByText(/文件已重新核验/).waitFor()
  assert.ok(
    await dialog
      .locator('label input')
      .evaluateAll((els) =>
        els.every(
          (el) => el.clientWidth <= 20 && el.parentElement.scrollWidth <= el.parentElement.clientWidth,
        ),
      ),
  )
  await page.screenshot({ path: 'local/recovery.png' })
  await button('创建草稿并预检').click()
  await button('排队运行').waitFor()
  assert.match(await page.locator('.starting-mode').innerText(), /下一步/)
  assert.equal((await api('/runs')).total, 1)
  assert.deepEqual(await api(path + '/snapshot'), original)
  await page.keyboard.press('Escape')
  await page.locator('.panel-toggle').click()
  await page.locator('.run-panel').waitFor()
  assert.equal(await dialog.count(), 0)
  await page.locator('[data-run="' + id + '"]').click()
  await button('恢复建议').click()
  await dialog.getByText(/步续训/).waitFor()
  await dialog.getByRole('radio').last().click()
  await button('仅创建草稿').click()
  await page.locator('.page-tab[aria-selected=true]').filter({ hasText: '副本' }).waitFor()
  assert.equal((await api('/runs')).total, 1)
  assert.equal(await page.getByRole('dialog').count(), 0)
  console.log('recovery creates editable tabs and never submits, original untouched')
}, opts)

// Exercise the real space guard on its own test volume without filling the disk.
const guarded = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  await submitNative(
    page,
    guarded.native.replace('save_every = 2', 'save_every = 2\ncheckpoint_reserve_gib = 10000000'),
  )
  const run = page.locator('.run-body[data-status=stopped]')
  await run.waitFor({ timeout: 60000 })
  const path = '/runs/' + (await run.getAttribute('data-current'))
  const state = await api(path)
  assert.equal(state.result.metrics.disk_guard, 1)
  assert.equal(state.result.checkpoints.at(-1).step, 1)
  assert.ok((await api('/runs')).paused)
  const advice = await api(path + '/recovery')
  assert.equal(advice.kind, 'disk')
  assert.equal(advice.resume_check.step, 1)
  await page.getByRole('button', { name: '恢复建议' }).click()
  const dialog = page.getByRole('dialog', { name: '恢复建议' })
  await dialog.getByText(/输出盘接近预留值/).waitFor()
  await dialog.locator('summary').click()
  await dialog
    .locator('code')
    .filter({ hasText: /输出盘仅余.*GiB/ })
    .waitFor()
  await dialog.getByText(/文件已重新核验/).waitFor()
  assert.ok(await dialog.getByRole('radio').first().isChecked())
  assert.equal((await api('/runs')).total, 1)
  console.log('PASS disk guard stops, pauses queue and suggests checked step 1 without an exception')
}, guarded)

// Inject failure events into a dedicated, paused queue. No GPU allocation, damaged files or real OOM.
const test = async (test, reason, native, change, verify) => {
  const opts = await fixture()
  await withPage(async (page, server) => {
    const { api } = await http(server)
    await api('/queue', { paused: true })
    const button = (name) => page.getByRole('button', { name, exact: true })
    await submitNative(page, native(opts.native))
    const run = page.locator('.run-body')
    await page.locator('.run-body[data-status=queued]').waitFor()
    const id = await run.getAttribute('data-current')
    const path = '/runs/' + id
    const original = await api(path + '/snapshot')
    execFileSync(
      process.env.LP_PYTHON,
      [
        '-B',
        '-X',
        'utf8',
        '-c',
        `import sys
from pathlib import Path
from lp_service.store import Store,status
home=Path(sys.argv[1])
assert home.name.startswith("qa-run-") and home.parent.name=="local"
store=Store(home,initialize=False)
with store.connection(True) as db:
 assert store.paused(db)
 assert db.execute("SELECT status FROM runs WHERE id=?",(sys.argv[2],)).fetchone()[0]=="queued"
 status(db,sys.argv[2],"failed",error=sys.argv[3])`,
        opts.home,
        id,
        reason,
      ],
      { windowsHide: true },
    )
    await page.locator('.run-body[data-status=failed]').waitFor()
    const tip = await api(path + '/recovery')
    assert.equal(tip.change.key, change)
    await button('恢复建议').click()
    const dialog = page.getByRole('dialog', { name: '恢复建议' })
    const opt = dialog.getByRole('checkbox')
    await opt.waitFor()
    assert.ok(!(await opt.isChecked()))
    if (test === 'vram') {
      const choices = dialog.getByLabel('选择一项调整')
      await choices.selectOption('1')
      await opt.check()
      await choices.selectOption('0')
      assert.ok(!(await opt.isChecked()))
    }
    await opt.check()
    const start = page.waitForResponse(
      (r) => r.request().method() === 'POST' && r.url().endsWith('/checks'),
    )
    await button('创建草稿并预检').click()
    const key = (await (await start).json()).id
    const done = await waitUntil(async () => {
      const x = await api('/checks/' + key)
      return x.state !== 'checking' && x
    })
    assert.equal(done.state, 'ready', JSON.stringify(done.error))
    verify(original.config, done.effective)
    assert.deepEqual(await api(path + '/snapshot'), original)
    assert.equal((await api('/runs')).total, 1)
    assert.equal((await api('/runs?active=true')).total, 0)
    console.log('PASS', test, 'explicit proposal preflight and original config unchanged')
  }, opts)
}
await test(
  'nonfinite',
  '训练更新时梯度总范数出现非有限值',
  (s) => s,
  'training.learning_rate',
  (a, b) => assert.equal(a.training.learning_rate / 2, b.training.learning_rate),
)
await test(
  'cache',
  '文本缓存校验失败',
  (s) => s,
  'runtime.cache_dir',
  (a, b) => {
    assert.notEqual(a.runtime.cache_dir, b.runtime.cache_dir)
    assert.match(b.runtime.cache_dir, /retry-/)
  },
)
await test(
  'vram',
  'CUDA out of memory',
  (s) => s.replace('device = "cpu"', 'device = "cuda"').replace('precision = "fp32"', 'precision = "bf16"'),
  'runtime.low_vram',
  (a, b) => {
    assert.ok(!a.runtime.low_vram && b.runtime.low_vram)
    assert.equal(a.training.batch_size, b.training.batch_size)
  },
)
