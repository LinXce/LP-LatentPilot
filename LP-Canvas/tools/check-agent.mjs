import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { fixture, http, waitUntil } from './flows.mjs'

const opts = await fixture()
console.log('Agent fixture', opts.home)
function agent(action, body, digest) {
  const result = spawnSync(
    process.env.LP_PYTHON,
    [
      '-I',
      '-B',
      '-X',
      'utf8',
      '-m',
      'lp_trainer',
      'agent',
      action,
      '--home',
      opts.home,
      '--input',
      '-',
      ...(digest ? ['--digest', digest] : []),
    ],
    { input: JSON.stringify(body), encoding: 'utf8', windowsHide: true, timeout: 30000 },
  )
  assert.equal(result.status, 0, result.stdout || result.stderr)
  return JSON.parse(result.stdout)
}
const save = (input) => agent('apply', input, agent('plan', input).digest).saved
const ref = ({ id, revision }) => ({ id, revision })

await withPage(async (page, server) => {
  const { api } = await http(server)
  const roots = agent('roots', {}).roots
  const pick = (role) => roots.find((r) => r.role === role).ref
  const model = save({
    kind: 'model',
    name: '本机模型',
    params: { 'components.base_model': 'moss_image_base', 'model.root': pick('models') },
  })
  const dataset = save({ kind: 'dataset', name: '图文对', params: { 'data.directory': pick('data') } })
  const graph = save({
    kind: 'workflow',
    name: 'Agent 离线 LoRA',
    nodes: {
      model: { use: ref(model) },
      subset: { use: ref(dataset) },
      output: { params: { 'output.parent': pick('output') } },
      runtime: {
        kind: 'runtime',
        x: 310,
        y: 730,
        params: { 'runtime.device': 'cpu', 'training.precision': 'fp32' },
      },
      dataset: { params: { 'data.resolution': 64 } },
      adapter: { params: { 'lora.rank': 4, 'lora.alpha': 4 } },
      train: { params: { 'training.max_steps': 4 } },
    },
    connect: [{ source: 'runtime', target: 'train', port: 'runtime' }],
  })
  assert.equal(agent('check', { ...ref(graph), full: true }).state, 'ready')
  const button = (name) => page.getByRole('button', { name, exact: true })
  const draft = () => page.evaluate(() => localStorage.getItem('lp.canvas.workflow.v1'))
  await page.evaluate(() => {
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: {
        writeText: async (text) => {
          window.agentText = text
        },
      },
    })
  })
  await page.waitForTimeout(550)
  const before = await draft()
  for (const [name, row] of [
    ['模型管理', model],
    ['数据集管理', dataset],
    ['工作流管理', graph],
  ]) {
    await button(name).click()
    await page.getByRole('heading', { name: row.name, exact: true }).waitFor()
    await button('复制给 Agent').click()
    await page.getByText(/已复制第 1 版引用/).waitFor()
    const text = await page.evaluate(() => window.agentText)
    assert.equal(text.split('\n')[0], 'LP-LatentPilot 本机资源库')
    assert.deepEqual(JSON.parse(text.split('\n')[1]), { kind: row.kind, ...ref(row) })
    assert.ok(!text.includes(opts.home) && !text.includes('model.root'))
  }
  await page.screenshot({ path: resolve(opts.home, 'agent-reference.png') })
  const latest = save({
    kind: 'workflow',
    ...ref(graph),
    name: 'Agent 已更新',
    nodes: { train: { params: { 'training.batch_size': 2 } } },
  })
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  await page.getByText(/已刷新到第 2 版/).waitFor()
  assert.equal(await draft(), before)
  const persisted = await api('/library/' + latest.id)
  assert.equal(persisted.revision, 2)
  await page.evaluate(() => Object.defineProperty(navigator, 'clipboard', { value: undefined }))
  await button('复制给 Agent').click()
  const fallback = page.locator('.agent-manual textarea')
  assert.match(await fallback.inputValue(), /"revision":2/)
  await page.setViewportSize({ width: 375, height: 760 })
  assert.ok(await page.locator('.shelf-detail').evaluate((el) => el.scrollWidth <= el.clientWidth + 1))
  await page.screenshot({ path: resolve(opts.home, 'agent-mobile.png') })
  await page.setViewportSize({ width: 1440, height: 900 })
  await button('打开工作流').click()
  await page.locator('.resource-window').waitFor({ state: 'hidden' })
  await page.waitForTimeout(550)
  const active = JSON.parse(await draft())
  assert.equal(active.nodes.find((node) => node.id === 'train').params['training.batch_size'], 2)
  const { id } = await api('/checks', { flow: active, target: active.target })
  const checked = await waitUntil(async () => {
    const report = await api('/checks/' + id)
    return report.state !== 'checking' && report
  })
  assert.equal(checked.state, 'ready', JSON.stringify(checked.error))
  assert.equal(checked.effective.training.batch_size, 2)
  assert.equal(checked.effective.model.offline, true)
  assert.equal(checked.effective.data.directory, resolve(process.env.LP_FIXTURE, 'data'))
  assert.equal(checked.effective.model.root, resolve(process.env.LP_FIXTURE, 'model'))
  const shared = save({
    kind: 'workflow',
    ...ref(latest),
    nodes: { duration: { kind: 'value', x: 300, y: 900, params: { 'training.max_epochs': 5 } } },
    connect: [{ source: 'duration', target: 'train', port: 'value' }],
  })
  const report = agent('check', { ...ref(shared), full: true })
  assert.equal(report.state, 'ready')
  assert.equal(report.plan.total_steps, 5 * checked.plan.steps_per_epoch)
  const local = await api('/library/' + shared.id)
  assert.equal(local.payload.nodes.find((n) => n.id === 'train').params['training.max_steps'], 4)
  console.log('PASS agent preflight uses shared epochs and preserves the local step draft')
  console.log(
    'PASS agent JSON edits, three clipboard references, focus refresh, mobile fallback, draft isolation and actual preflight',
  )
}, opts)
