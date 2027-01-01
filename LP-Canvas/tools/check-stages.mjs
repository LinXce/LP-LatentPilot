import { readFile, readdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import { engine } from './with-engine.mjs'
import { fixture, http } from './flows.mjs'
import assert from 'node:assert/strict'

const opts = await fixture()
let server = await engine(opts)
console.log('home', server.home)
try {
  const { api, work } = await http(server)
  const sample =
    '\n[sample]\nprompts = ["blue"]\nnegative_prompt = "red"\nwidth = 64\nheight = 64\nsteps = 200\nskip_layer = -1\nevery_steps = 1\n'
  for (const stage of ['prepare', 'cache-latents', 'cache-text', 'sample_progress']) {
    const req = await work(opts.native + (stage === 'sample_progress' ? sample : ''))
    const job = await api('/runs', req)
    const path = '/runs/' + job.id
    let sent = false,
      end
    const until = Date.now() + 120000
    while (Date.now() < until) {
      const row = await api(path)
      if (['failed', 'stopped', 'succeeded', 'interrupted'].includes(row.status)) {
        end = row
        break
      }
      if (!sent && row.status === 'running' && (row.stage === stage || row.activity?.event === stage)) {
        await api(path + '/control', { action: 'stop' })
        sent = true
      }
      await new Promise((done) => setTimeout(done, 40))
    }
    assert.ok(sent, 'missed ' + stage)
    assert.equal(end.status, 'stopped', end.error || end.status)
    const snapshot = await api(path + '/snapshot')
    assert.deepEqual(snapshot.flow, req.flow)
    assert.ok(snapshot.native.includes('max_steps'))
    if (end.result) {
      assert.equal(end.result.integrity, 'verified')
      assert.deepEqual(end.result.documents.slice().sort(), ['config.toml', 'workflow.lpflow.json'])
      assert.equal(await readFile(resolve(end.directory, 'config.toml'), 'utf8'), snapshot.native)
      assert.deepEqual(
        JSON.parse(await readFile(resolve(end.directory, 'workflow.lpflow.json'), 'utf8')),
        snapshot.flow,
      )
    } else {
      // Preparation may stop before the engine even initializes a run.
      assert.equal(stage, 'prepare')
      if (end.directory) assert.deepEqual(await readdir(end.directory), [])
    }
    const saved = end.result?.checkpoints || []
    console.log(
      stage,
      end.status,
      'verified checkpoints',
      saved.map((x) => x.step),
    )
    if (stage === 'sample_progress') {
      assert.ok(saved.length && saved.at(-1).step === end.result.step)
      assert.equal(end.result.integrity, 'verified')
    } else {
      assert.equal(saved.length, 0)
      assert.equal(end.progress, null)
    }
  }
  console.log('PASS prepare, both cache stages, active sampling')
} finally {
  await server.stop()
}
