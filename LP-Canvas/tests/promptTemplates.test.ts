import test from 'node:test'
import assert from 'node:assert/strict'
import { blank, newBlock, readWorkflow } from '../src/flow/graph.ts'
import { fromPreset, promptProblem, splitLines, templateBody } from '../src/prompts/templates.ts'

const size = { width: 768, height: 1024 }
test('bulk input is explicit and saved prompt rows are independent copies', () => {
  const rows = splitLines('  warm light\r\n \n blue sky \r', size)
  assert.deepEqual(rows, [
    { prompt: 'warm light', ...size },
    { prompt: 'blue sky', ...size },
  ])
  rows[0].prompt += ' \nsoft focus'
  const body = templateBody('晴天', { rows, negative: 'text' })
  assert.equal(body.payload.target, '')
  assert.deepEqual(Object.keys(body.payload.nodes[0].params), ['sample.prompts', 'sample.negative_prompt'])
  rows[1].width = 512
  const saved = readWorkflow(JSON.stringify(body.payload))
  const applied = fromPreset(saved)
  assert.equal(applied.rows[1].width, 768)
  assert.equal(applied.rows[0].prompt, 'warm light \nsoft focus')
  applied.rows[1].width = 640
  assert.equal(fromPreset(saved).rows[1].width, 768)
})
test('legacy text inherits target size, generic preset seed survives renaming only', () => {
  const flow = blank('旧版')
  flow.nodes = [newBlock('prompts', 0, 0, { 'sample.prompts': ['旧版文本'], 'sample.seed': 91 })]
  const set = fromPreset(flow, size)
  assert.deepEqual(set.rows, [{ prompt: '旧版文本', ...size }])
  const body = templateBody('新名称', set, { id: 'abc', revision: 3, name: flow.name, flow, size })
  assert.equal(body.revision, 3)
  assert.deepEqual(body.payload.nodes[0].params, flow.nodes[0].params)
  assert.equal(flow.name, '旧版')
  assert.equal(templateBody('新副本', set).payload.nodes[0].params['sample.seed'], undefined)
})
test('negative only templates do not replace the list with a blank prompt', () => {
  const set = { rows: [], negative: 'noisy' }
  assert.equal(promptProblem(set, {}), undefined)
  assert.deepEqual(templateBody('只存负向', set).payload.nodes[0].params, {
    'sample.negative_prompt': 'noisy',
  })
  assert.ok(promptProblem({ rows: [] }, {}))
  assert.ok(promptProblem({ rows: [], negative: '\0' }, {}))
  assert.match(promptProblem({ rows: [{ ...size, width: 771, prompt: 'fox' }] }, {})!, /16/)
})
