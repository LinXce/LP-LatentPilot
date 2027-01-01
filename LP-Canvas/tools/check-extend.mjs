import { withPage } from './with-engine.mjs'
import { fixture, http, waitUntil, submitNative } from './flows.mjs'
import assert from 'node:assert/strict'
const opts = await fixture()
await withPage(async (page, server) => {
  const { api } = await http(server)
  const button = (name) => page.getByRole('button', { name, exact: true })
  const terminal = async (previous = '') =>
    waitUntil(async () => {
      const id = await page.locator('.run-body').getAttribute('data-current')
      if (!id || id === previous) return false
      const r = await api('/runs/' + id)
      if (['failed', 'interrupted'].includes(r.status))
        throw Error(JSON.stringify([r.error, r.result?.issues]))
      return r.status === 'succeeded' && r
    })
  const conf = opts.native.replace('seed = 42', 'seed = 42\nschedule = "cosine"\nema_window=0.5')
  await submitNative(page, conf)
  let r = await terminal(),
    extra = 0
  for (const epochs of [false, true]) {
    await button('产物').click()
    await button('追加训练').click()
    const modal = page.getByRole('dialog')
    await modal.getByRole('button', { name: epochs ? '轮次' : '步数', exact: true }).click()
    const n = epochs ? 1 : 3
    await page.getByLabel('追加数量').fill(String(n))
    const added = epochs ? n * r.plan.steps_per_epoch : n
    extra += added
    await button('创建追加训练草稿').click()
    await page.locator('.branch-info').filter({ hasText: '来源' }).waitFor()
    await button('预检').click()
    await page.locator('.resume-changes').waitFor()
    assert.match(await page.locator('.resume-changes').textContent(), /追加/)
    await button('排队运行').click()
    const s = await terminal(r.id)
    assert.equal(s.start_step, r.plan.total_steps)
    assert.equal(s.progress.step, r.plan.total_steps + added)
    assert.equal(s.result.integrity, 'verified')
    assert.equal((await api('/runs/' + s.id + '/snapshot')).config.training.extra_steps, extra)
    assert.notEqual(s.directory, r.directory)
    assert.equal((await api('/runs/' + r.id)).progress.step, r.progress.step)
    const ev = await api('/runs/' + s.id + '/events?metrics=true')
    assert.equal(ev.events[0].step, r.progress.step + 1)
    console.log('extended', s.start_step, s.progress.step, s.result.integrity)
    r = s
  }
  const f = await api('/runs/' + r.id + '/artifacts')
  const asset = f.checkpoints.find((x) => x.step === r.plan.total_steps).id
  for (const additional of [false, 0, -1, 0.4, 1e8])
    await api('/runs/' + r.id + '/derive', { mode: 'extend', additional, asset }, 422)
  const { flow } = await api('/runs/' + r.id + '/derive', { mode: 'extend', additional: 2, asset })
  flow.nodes.find((n) => n.kind === 'train').params['training.max_steps'] = 21
  const c = await api('/checks', { flow, target: flow.target })
  const end = await waitUntil(async () => {
    const q = await api('/checks/' + c.id)
    return q.state !== 'checking' && q
  })
  assert.equal(end.state, 'failed')
}, opts)
