import { captureSave } from './save-picker.mjs'
import { withPage } from './with-engine.mjs'
import { fixture, submitNative, http, waitUntil } from './flows.mjs'
import assert from 'node:assert/strict'
import { stat, readFile, cp, mkdir, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { createHash } from 'node:crypto'

const opts = await fixture()
opts.native =
  opts.native
    .replace('[lora]', '[lora]\ndown_init = "weight_svd_nodc"\nsvd_drop_loud = 1')
    .replace('[training]', '[training]\nema_window = 0.25') +
  '\n[sample]\nprompts = ["blue"]\nnegative_prompt = "red"\nwidth = 64\nheight = 64\nsteps = 6\nskip_layer = -1\nevery_steps = 2\nat_end = true\nuse_ema = true\n'
console.log('history', opts.home)
await withPage(async (page, server) => {
  const { api } = await http(server)
  const body = page.locator('.run-body')
  const button = (name) => page.getByRole('button', { name, exact: true })
  const save = () => page.evaluate(() => JSON.parse(localStorage.getItem('lp.canvas.workflow.v1')))
  const done = async () => {
    await page
      .locator('.run-body:is([data-status=succeeded],[data-status=failed],[data-status=interrupted])')
      .waitFor({ timeout: 100000 })
    const id = await body.getAttribute('data-current')
    const row = await api('/runs/' + id)
    console.log(id, row.status, row.start_step, row.progress?.step)
    assert.equal(row.status, 'succeeded', row.error)
    return row
  }
  await submitNative(page, opts.native)
  const original = await done(),
    id = original.id
  const record = await api('/runs/' + id + '/snapshot')
  const files = await api('/runs/' + id + '/artifacts')
  assert.ok(files.exports.some((f) => f.ema))
  assert.deepEqual(files.documents.sort(), ['config.toml', 'workflow.lpflow.json'])
  const submitted = async () => {
    assert.deepEqual(
      JSON.parse(await readFile(resolve(original.directory, 'workflow.lpflow.json'), 'utf8')),
      record.flow,
    )
    assert.equal(await readFile(resolve(original.directory, 'config.toml'), 'utf8'), record.native)
    const resolved = JSON.parse(await readFile(resolve(original.directory, 'resolved.json'), 'utf8'))
    assert.equal(resolved.run_id, id)
    assert.deepEqual(resolved.config.training, record.config.training)
    assert.equal(resolved.config.output.directory, original.directory)
  }
  await submitted()
  const evidence = async () =>
    Promise.all(
      [...files.exports, ...files.checkpoints].map(async (item) => {
        const file = resolve(
          original.directory,
          item.path,
          ...(files.checkpoints.includes(item) ? ['manifest.json'] : []),
        )
        const info = await stat(file)
        return [
          info.mtimeMs,
          info.size,
          createHash('sha256')
            .update(await readFile(file))
            .digest('hex'),
        ]
      }),
    )
  const before = await evidence()
  const inDraft = page.locator('[id="in-training.max_steps"]')
  await inDraft.fill('6')
  await inDraft.press('Tab')
  await button('查看运行画布').click()
  await button('回到草稿').waitFor()
  const row = page.locator('.library .entry[data-kind=model]')
  await row.locator('.choice-name').click()
  await row.locator('.node-note').waitFor()
  assert.equal(await row.locator('.choice-add').isDisabled(), true)
  assert.equal(await row.locator('.choice-name').getAttribute('draggable'), 'false')
  assert.equal(await inDraft.inputValue(), '4')
  assert.equal(await inDraft.isDisabled(), true)
  assert.equal(await page.locator('.run-body').getAttribute('data-current'), id)
  assert.equal(await page.locator('.facts').isVisible(), true)
  await button('回到草稿').click()
  assert.equal(await inDraft.inputValue(), '6')
  await button('快照').click()
  await page.getByText(/处输入差异/).waitFor()
  await submitted()
  for (const [label, content] of [
    ['导出任务工作流', record.flow],
    ['导出训练参数', record.native],
  ]) {
    const readSaved = await captureSave(page)
    await button(label).click()
    const file = await readSaved()
    const text = file.content
    assert.deepEqual(typeof content === 'string' ? text : JSON.parse(text), content)
  }
  await button('查看只读画布').click()
  await button('回到草稿').waitFor()
  assert.equal(await inDraft.inputValue(), '4')
  assert.ok((await inDraft.isDisabled()) && (await page.locator('.topbar .primary').isDisabled()))
  await page.keyboard.press('Control+z')
  await page.waitForTimeout(420)
  assert.equal((await save()).nodes.find((n) => n.kind === 'train').params['training.max_steps'], 6)
  await button('回到草稿').click()
  assert.equal(await inDraft.inputValue(), '6')
  await page.locator('.panel-toggle').click()
  await button('复制为新工作流').click()
  await page.locator('.page-tab[aria-selected=true]').filter({ hasText: '副本' }).waitFor()
  assert.equal(await inDraft.inputValue(), '4')
  for (const mode of ['state', 'weights', 'ema']) {
    if (!(await body.isVisible())) await page.locator('.panel-toggle').click()
    await page.locator('[data-run="' + id + '"]').click()
    await page.locator('.run-body[data-current="' + id + '"]').waitFor()
    await button('产物').click()
    await page.locator('.task-documents').getByText('workflow.lpflow.json').waitFor()
    await page.locator('.task-documents').getByText('config.toml').waitFor()
    const group = page.locator('.artifact-item')
    if (mode === 'state') {
      assert.ok(await button('追加训练').isEnabled())
      await button('从此续训').click()
    } else {
      await group
        .filter({ hasText: mode === 'ema' ? 'EMA' : '普通权重' })
        .filter({ hasText: '第 4 步' })
        .getByText('用此权重初始化')
        .click()
    }
    await page.locator('.branch-info').filter({ hasText: '来源' }).waitFor()
    await page.locator('.topbar .primary').click()
    await button('排队运行').waitFor({ timeout: 20000 })
    const message = await page.locator('.starting-mode').innerText()
    assert.match(message, mode === 'state' ? /下一步 3/ : mode === 'ema' ? /EMA.*第 0 步/ : /第 0 步/)
    if (mode === 'state') {
      await page.screenshot({ path: 'local/history.png' })
      await api('/queue', { paused: true })
    }
    await button('排队运行').click()
    await page.locator('.run-body:not([data-current="' + id + '"])').waitFor()
    if (mode === 'state') {
      await page.locator('.run-body[data-status=queued]').waitFor()
      assert.equal(await body.locator('.run-meter i').evaluate((el) => el.style.width), '50%')
      assert.match(await body.locator('.facts').innerText(), /2 \/ 4/)
      const mini = await page.context().newPage()
      try {
        await mini.goto(server.url + '/monitor.html')
        await mini.locator('#stage[data-state=queued]').waitFor()
        assert.equal(await mini.locator('#step').innerText(), '2')
        assert.equal(await mini.locator('#percent').innerText(), '50%')
      } finally {
        await mini.close()
        await api('/queue', { paused: false })
      }
    }
    const next = await done()
    assert.equal(next.start_step, mode === 'state' ? 2 : 0)
    assert.notEqual(next.directory, original.directory)
    const derived = await api('/runs/' + next.id + '/snapshot')
    assert.equal(derived.config.lora.down_init, mode === 'state' ? 'weight_svd_nodc' : 'kaiming')
    assert.equal(derived.config.lora.svd_drop_loud, mode === 'state' ? 1 : 0)
    assert.ok(derived.initialization_digest)
    const events = await api('/runs/' + next.id + '/events?metrics=true')
    assert.deepEqual(
      events.events.map((e) => e.step),
      mode === 'state' ? [3, 4] : [1, 2, 3, 4],
    )
  }
  const pick = async (kind, item, status = 200) =>
    api('/runs/' + id + '/derive', { mode: kind, asset: item.id }, status)
  const reject = async (flow) => {
    const { id: check } = await api('/checks', { flow, target: flow.target })
    const v = await waitUntil(async () => {
      const detail = await api('/checks/' + check)
      return detail.state !== 'checking' && detail
    })
    assert.equal(v.state, 'failed', JSON.stringify(v.error))
    assert.ok(v.error.message.length > 3)
    console.log('blocked', v.error.message.slice(0, 68))
  }
  await pick(
    'state',
    files.checkpoints.find((f) => f.step === 4),
    422,
  )
  const saved = files.checkpoints.find((f) => f.step === 2)
  const resumed = (await pick('state', saved)).flow
  const state = resumed.nodes.find((n) => n.kind === 'state')
  state.origin.step = 1
  await reject(resumed)
  const root = state.params['resume.state'].split('/')[0]
  delete state.origin
  const copy = resolve(opts.home, 'output', '损坏 保存点')
  await cp(resolve(original.directory, saved.path), copy, { recursive: true })
  state.params['resume.state'] = root + '/损坏 保存点'
  await writeFile(resolve(copy, 'trainable.safetensors'), Buffer.from('incomplete'))
  await reject(resumed)
  await mkdir(resolve(opts.home, 'output', '未提交'))
  state.params['resume.state'] = root + '/未提交'
  await reject(resumed)
  const replaced = (await pick('weights', files.exports[0])).flow
  replaced.nodes.find((n) => n.kind === 'weights').params['resume.weights'] =
    root + '/' + original.directory.split(/[\\/]/).at(-1) + '/' + files.exports[1].path
  await reject(replaced)
  assert.equal((await api('/runs')).total, 4)
  assert.deepEqual(await evidence(), before)
  assert.deepEqual(await api('/runs/' + id + '/snapshot'), record)
  console.log(
    'PASS immutable snapshot and unsaved draft, copy, exact resume range, reset optimizer step for ordinary and EMA, unique results',
  )
}, opts)
