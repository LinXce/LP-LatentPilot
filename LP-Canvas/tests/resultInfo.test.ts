import assert from 'node:assert/strict'
import test from 'node:test'
import {
  followTask,
  latestResult,
  reportTab,
  resultLine,
  runningLine,
  type Sample,
} from '../src/run/queueHints.ts'
import {
  fileProblem,
  folderProblem,
  fullWeightPath,
  resultFiles,
  runNotice,
} from '../src/run/resultInfo.ts'
import contract from './contract-v1.json' with { type: 'json' }
import type { Artifact, Report, Run } from '../src/run/protocol.ts'

const file = (step: number, extra: Partial<Artifact> = {}): Artifact => ({
  id: 'item-' + step,
  step,
  bytes: 100,
  path: 'exports/test-' + step + '.safetensors',
  sha256: 'verified',
  ...extra,
})
test('latest export and restartable state require sealed entries and choose the proper step', () => {
  const normal = file(8)
  const ema = file(8, { ema: true })
  const state = file(7)
  const checks = [file(12), file(9, { inspect_only: true }), state, file(8, { id: '' })]
  const exports = [ema, file(9, { sha256: '' }), file(10, { id: '' }), normal, file(4)]
  const sources = { samples: [], exports, checkpoints: checks }
  const before = JSON.stringify(sources)
  const found = resultFiles(sources, 12)
  assert.equal(found.weight, normal)
  assert.equal(found.resume, state)
  assert.equal(JSON.stringify(sources), before)
  assert.equal(resultFiles({ ...sources, exports: [file(1), ema] }, 7).weight, ema)
  assert.equal(resultFiles(sources, 7).resume, undefined)
  assert.deepEqual(resultFiles(undefined, 10), { weight: undefined, resume: undefined })
})
test('file path is display-only and preserves the output directory spelling', () => {
  const base = 'H:\\输出\\同名-20261223-002'
  const part = 'exports/第 3 步.safetensors'
  assert.equal(fullWeightPath(base, part), base + '\\exports\\第 3 步.safetensors')
  assert.equal(fullWeightPath('/tmp/out/', part), '/tmp/out/' + part)
  for (const invalid of [
    'x.safetensors',
    'exports/../x.safetensors',
    'exports/..\\x.safetensors',
    'exports/log.txt',
    'exports/C:bad.safetensors',
  ])
    assert.equal(fullWeightPath(base, invalid), '')
  assert.equal(fullWeightPath('', part), '')
})
test('the mini progress view never counts sampling iterations as training updates or shows an old ETA during verification', () => {
  const r: Sample = {
    name: 'one',
    stage: 'train',
    status: 'running',
    activity: null,
    start_step: 2,
    plan: { total_steps: 100 },
    progress: { step: 13, it_per_sec: 0.5, eta_seconds: 90 },
  }
  const t = runningLine(r)
  assert.equal(t.steps, '13 / 100 步')
  assert.equal(t.percent, 13)
  assert.match(t.detail, /^0\.50 it\/s.*1分 30秒$/)
  const drawing = runningLine({
    ...r,
    activity: { event: 'sample_progress', iteration: 99, iterations: 120 },
  })
  assert.equal(drawing.phase, '采样 99 / 120')
  assert.equal(drawing.steps, t.steps)
  assert.equal(drawing.detail, '')
  assert.equal(runningLine({ ...r, status: 'verifying' }).detail, '')
  assert.equal(runningLine({ ...r, progress: null }).percent, 2)
})
test('result shortcuts never guess a run id from a same-name job', () => {
  const current = { id: 'abc', name: 'same', status: 'running' } as Run
  const other = { id: 'xyz', name: 'same', status: 'failed' } as const
  const done = { id: 'abc', name: 'same', status: 'succeeded' } as const
  assert.equal(followTask(other, [other, current]), current)
  assert.equal(followTask(current, [other]), current)
  assert.equal(latestResult(current, [other]), undefined)
  assert.equal(latestResult(current, [other, done]), done)
  assert.equal(latestResult(undefined, [done], other), undefined)
  assert.match(resultLine(done), /查看产物/)
  assert.match(resultLine(other), /查看日志/)
  assert.equal(reportTab('interrupted'), '日志')
  assert.equal(reportTab('stopped'), '产物')
  assert.equal(reportTab('canceled'), '指标')
})
test('canceled, paused, stopped, failed and saved tasks give different guidance', () => {
  const row = { error: '', plan: { total_steps: 12 } } as Run
  const details = { issues: [], checkpoints: [file(5)], exports: [file(5)] } as unknown as Report
  assert.match(runNotice({ ...row, status: 'queued' }, undefined, true), /继续/)
  assert.match(runNotice({ ...row, status: 'stopped' }, details, false), /记录了第 5 步/)
  const checked = { ...details, file_check: { ...contract.run_tools.file_check, directory: 'ok' as const } }
  assert.match(runNotice({ ...row, status: 'stopped' }, checked, false), /可从第 5 步/)
  assert.match(fileProblem(checked), /1 份权重、1 张样图、1 份配置文件/)
  assert.equal(folderProblem(checked), '')
  for (const directory of ['unconfirmed', 'unavailable'] as const) {
    const missing = { ...checked, file_check: { ...checked.file_check, directory } }
    assert.match(folderProblem(missing), /目录/)
    assert.equal(runNotice({ ...row, status: 'stopped' }, missing, false), folderProblem(missing))
  }
  assert.doesNotMatch(
    runNotice({ ...row, status: 'stopped' }, { ...details, checkpoints: [] }, false),
    /从第/,
  )
  assert.match(runNotice({ ...row, status: 'canceled' }, undefined, false), /没有开始/)
  assert.equal(runNotice({ ...row, status: 'failed', error: '停止原因' }, undefined, false), '停止原因')
  assert.match(
    runNotice({ ...row, status: 'succeeded' }, { ...details, metrics: { sample_errors: 2 } }, false),
    /采样失败 2 次/,
  )
})
