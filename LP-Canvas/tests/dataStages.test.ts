import test from 'node:test'
import assert from 'node:assert/strict'
import {
  before,
  connect,
  example,
  link,
  newBlock,
  node,
  offline,
  readWorkflow,
  staged,
} from '../src/flow/graph.ts'
import {
  separateStageData,
  sharedStageData,
  addDataStage,
  changeStageStart,
  changeStageEnd,
  stageBoundary,
  switchDataUnits,
  modelDuration,
  dataStages,
  scheduleFor,
  settingsText,
  sources,
  endStep,
  endEpoch,
} from '../src/flow/dataStages.ts'
import { epochAt, epochEnd, nextEpochEvent } from '../src/flow/dataTimeline.ts'
import { eventMarks, nextEvent, type Timeline } from '../src/flow/timeline.ts'
import { modelChain } from '../src/flow/graph.ts'
import { trialCopy, trialPlan } from '../src/flow/trial.ts'
import { appendStage } from '../src/flow/stages.ts'
import { availableTemplates } from '../src/flow/templates.ts'
import { filterTemplates, templateList } from '../src/flow/templateSearch.ts'
import type { Plan } from '../src/flow/checkReport.ts'
import { checkedDatasets } from '../src/flow/checkedDatasets.ts'
import type { Check } from '../src/flow/checkReport.ts'
import { reviewBranch } from '../src/flow/preparation.ts'
import { hints } from '../src/flow/hints.ts'

test('start and end edits preserve dataset order and step and epoch drafts survive saving', () => {
  const w = example()
  const task = node(w, 'train')!
  const pair = addDataStage(w, task, { end: 1000, total: 2000, resolution: 768, newSource: true })
  const initial = { ...w, ...pair.change }
  const [a, b] = dataStages(initial, pair.schedule).map((r) => r.stage)
  const ranges = (flow: typeof w) => dataStages(flow, pair.schedule).map((r) => [r.start, r.end, r.unit])
  assert.equal(stageBoundary(initial, a).editable, false)
  assert.equal(changeStageStart(initial, a, 5), undefined)
  assert.throws(() => changeStageStart(initial, b, 1))
  assert.throws(() => changeStageStart(initial, b, 2001))
  assert.throws(() => changeStageStart(initial, b, 2.5))
  const stepped = { ...initial, ...changeStageStart(initial, b, 801) }
  assert.deepEqual(ranges(stepped), [
    [1, 800, endStep],
    [801, 2000, endStep],
  ])
  assert.deepEqual(ranges(initial), [
    [1, 1000, endStep],
    [1001, 2000, endStep],
  ])
  const unitChange = { ...stepped, ...switchDataUnits(stepped, b, endEpoch) }
  assert.deepEqual(ranges(unitChange), [
    [1, 1, endEpoch],
    [2, 2, endEpoch],
  ])
  const shifted = changeStageEnd(unitChange, node(unitChange, a.id)!, endEpoch, 5)
  const expanded = { ...unitChange, nodes: shifted.nodes }
  assert.equal(shifted.shifted, 1)
  assert.deepEqual(ranges(expanded), [
    [1, 5, endEpoch],
    [6, 6, endEpoch],
  ])
  assert.deepEqual(
    dataStages(expanded, pair.schedule).map((r) => r.stage.id),
    [a.id, b.id],
  )
  assert.throws(() => changeStageEnd(expanded, node(expanded, b.id)!, endEpoch, 3))
  assert.throws(() => changeStageEnd(expanded, node(expanded, a.id)!, endEpoch, 1000000))
  const saved = readWorkflow(JSON.stringify(expanded))
  const stepDraft = { ...saved, ...switchDataUnits(saved, pair.schedule, endStep) }
  assert.deepEqual(ranges(stepDraft), ranges(stepped))
  const epochDraft = { ...stepDraft, ...switchDataUnits(stepDraft, pair.schedule, endEpoch) }
  assert.deepEqual(ranges(epochDraft), ranges(expanded))
  const review = reviewBranch(
    saved,
    'train',
    offline.capabilities.nodes,
    () => offline.catalogs['moss_image_base/lora'].fields,
  )
  assert.deepEqual(
    review.filter((r) => r.node.kind === 'subset').map((r) => r.node.id),
    [pair.fresh!.id, 'subset'],
  )
})

test('epoch schedules append in epochs, synchronize model phases and shorten to explicit updates for a trial', () => {
  const w = example()
  const task = node(w, 'train')!
  const created = addDataStage(w, task, {
    unit: endEpoch,
    end: 2,
    total: 5,
    resolution: 768,
    newSource: false,
  })
  const flow = { ...w, ...created.change }
  assert.throws(() =>
    addDataStage(flow, created.schedule, { unit: endStep, end: 8, resolution: 1280, newSource: true }),
  )
  const last = addDataStage(flow, created.schedule, { end: 8, resolution: 1280, newSource: true })
  const three = { ...flow, ...last.change }
  assert.deepEqual(
    dataStages(three, created.schedule).map((r) => r.stage.params),
    [{ [endEpoch]: 2 }, { [endEpoch]: 5 }, { [endEpoch]: 8 }],
  )
  const phase = appendStage(three, node(three, 'train')!)!
  assert.deepEqual(phase.stage.params, { 'training.max_epochs': 8 })
  const both = { ...three, ...phase.change }
  assert.equal(modelDuration(both, task, endEpoch), 8)
  const brief = trialCopy(both, 'train', { steps: 1 })
  assert.deepEqual(
    dataStages(brief, created.schedule).map((r) => r.stage.params),
    [{ [endStep]: 1 }, { [endStep]: 2 }, { [endStep]: 3 }],
  )
  const mixed = {
    ...flow,
    nodes: flow.nodes.map((n) => (n.id === created.stage.id ? { ...n, params: { [endStep]: 2 } } : n)),
  }
  assert.ok(
    hints(
      mixed,
      created.schedule,
      offline.capabilities.nodes.data_schedule,
      offline.catalogs['moss_image_base/lora'].fields,
    ).some((i) => i.message.includes('混用')),
  )
})

test('preflight preserves requested epochs and exposes the actual update windows', () => {
  const view = {
    effective: {
      data: {
        stages: [
          { end_epoch: 2, sources: [1], resolution: 768 },
          { end_epoch: 4, sources: [1], resolution: 1024 },
        ],
      },
    },
    plan: {
      data_stages: [
        { start: 1, end: 4, steps_per_epoch: 2 },
        { start: 5, end: 10, steps_per_epoch: 3 },
      ],
    },
  } as unknown as Check
  const ranges = (check: Check) =>
    checkedDatasets(check, undefined, () => '').rows.map((r) => [r.firstEpoch, r.lastEpoch, r.end])
  assert.deepEqual(ranges(view), [
    [1, 2, 4],
    [3, 4, 10],
  ])
  assert.deepEqual(ranges({ ...view, plan: undefined }), [
    [1, 2, undefined],
    [3, 4, undefined],
  ])
})

test('dataset schedules are searchable examples with shared or independent sources', () => {
  const features = offline.capabilities.features
  const all = availableTemplates(features)
  const examples = filterTemplates(all, '数据集排布')
  assert.deepEqual(
    examples.map((t) => t.title),
    ['渐进式分辨率训练', '多数据集分阶段训练'],
  )
  assert.deepEqual(
    filterTemplates(availableTemplates(features.filter((f) => f !== 'data_stages')), '数据集排布'),
    [],
  )
  const collapsed = templateList(all, 'Base', false)
  const expanded = templateList(all, 'Base', true)
  for (const [index, recipe] of examples.entries()) {
    assert.equal(recipe.group, '数据与续训')
    assert.ok(!collapsed.items.includes(recipe) && expanded.items.includes(recipe))
    const w = readWorkflow(JSON.stringify(recipe.create()))
    const rows = dataStages(w, scheduleFor(w, node(w, w.target)!))
    assert.deepEqual(
      rows.map((r) => [r.start, r.end, settingsText(w, r.processor)]),
      [
        [1, 1000, index === 0 ? '768' : '1024'],
        [1001, 2000, '1024'],
      ],
    )
    const sets = rows.map((r) => sources(w, r.processor))
    assert.deepEqual(
      sets.map((s) => s.length),
      [1, 1],
    )
    if (index === 0) assert.equal(sets[0][0], sets[1][0])
    else
      assert.deepEqual(
        sets.map(([s]) => s.label),
        ['数据集 A', '数据集 B'],
      )
    assert.equal(node(w, 'sample')!.params['sample.enabled'], false)
    assert.equal(node(w, 'output')!.params['training.save_every'], 1000)
  }
})

test('make a 768→1024 schedule while preserving the data, old duration and another task', () => {
  const w = example()
  const task = node(w, 'train')!
  task.params = { 'training.max_epochs': 50 }
  const source = node(w, 'subset')!
  source.params['data.directory'] = '@data/root'
  const proc = node(w, 'dataset')!
  proc.params = { 'data.resolution': 1024, 'data.bucket_step': 64, 'data.max_tokens': 4097 }
  const sibling = newBlock('train', 1200, 830)
  w.nodes.push(sibling)
  w.edges.push(link(proc.id, sibling.id, 'data'))
  const original = JSON.stringify(w)
  const pair = addDataStage(w, task, { end: 1000, total: 2000, resolution: 768, newSource: false })
  assert.equal(JSON.stringify(w), original)
  const flow = readWorkflow(JSON.stringify({ ...w, ...pair.change }))
  const rows = dataStages(flow, scheduleFor(flow, task))
  assert.deepEqual(
    rows.map((r) => [r.start, r.end, settingsText(flow, r.processor)]),
    [
      [1, 1000, '768'],
      [1001, 2000, '1024'],
    ],
  )
  assert.deepEqual(
    rows.map((r) => sources(flow, r.processor).map((s) => s.id)),
    [[source.id], [source.id]],
  )
  assert.ok(sharedStageData(flow, rows[0].processor))
  assert.equal(trialPlan(flow, task.id).staged, true)
  const short = trialCopy(flow, task.id, { steps: 1 })
  assert.equal(node(short, task.id)?.params['training.max_steps'], 2)
  assert.deepEqual(
    dataStages(short, scheduleFor(short, node(short, task.id)!)).map((r) => r.end),
    [1, 2],
  )
  const extra = newBlock('data_schedule', 0, 1000)
  const reused = {
    ...flow,
    nodes: [...flow.nodes, extra],
    edges: [...flow.edges, link(rows[0].stage.id, extra.id, 'data_stage')],
  }
  assert.throws(() => separateStageData(reused, rows[0].stage), /多个排布/)
  const detached = separateStageData(flow, rows[0].stage)!
  const independent = { ...flow, ...detached.change }
  assert.equal(sharedStageData(independent, rows[0].processor), false)
  assert.equal(sources(independent, rows[0].processor)[0].id, detached.selected)
  assert.equal(sources(independent, rows[1].processor)[0].id, source.id)
  assert.equal(sources(flow, rows[0].processor)[0].id, source.id)
  assert.equal(sources(independent, rows[0].processor)[0].y, rows[0].processor?.y)
  assert.equal(sources(independent, rows[1].processor)[0].y, rows[1].processor?.y)
  const later = { ...flow, ...separateStageData(flow, rows[1].stage)!.change }
  assert.equal(sources(later, rows[0].processor)[0].y, source.y)
  const forked = before(later, rows[1].stage.id, 'data')!
  assert.notEqual(forked.id, proc.id)
  assert.equal(sources(later, forked)[0].y, forked.y)
  assert.equal(before(later, sibling.id, 'data')?.id, proc.id)
  const duplicateProcessor = {
    ...flow,
    edges: flow.edges.map((e) => (e.target === rows[0].stage.id ? { ...e, source: proc.id } : e)),
  }
  const separated = separateStageData(duplicateProcessor, rows[0].stage)!
  const changed = { ...duplicateProcessor, ...separated.change }
  const copied = before(changed, rows[0].stage.id, 'data')
  assert.notEqual(copied?.id, proc.id)
  assert.equal(sources(changed, copied)[0].id, separated.selected)
  assert.equal(sources(changed, proc)[0].id, source.id)
  assert.equal(rows[0].stage.y < rows[1].stage.y, true)
  assert.equal(pair.processor.params['data.bucket_step'], 64)
  assert.equal(pair.processor.params['data.max_tokens'], 4097)
  assert.equal(before(flow, sibling.id, 'data')?.id, proc.id)
  assert.equal(staged(flow, task), true)
  const plain = {
    ...flow,
    edges: connect(
      flow,
      { node: proc.id, side: 'out', id: 'data' },
      { node: task.id, side: 'in', id: 'data' },
      offline.capabilities.nodes,
    ),
  }
  assert.equal(staged(plain, task), false)
  assert.deepEqual(node(plain, 'train')?.params, task.params)
  const third = addDataStage(flow, pair.schedule, { end: 3000, resolution: 1280, newSource: true })
  const next = { ...flow, ...third.change }
  assert.equal(third.fresh?.params['data.caption_format'], 'auto')
  assert.equal(third.fresh?.params['data.directory'], undefined)
  assert.notEqual(third.fresh?.id, source.id)
  assert.deepEqual(
    dataStages(next, pair.schedule).map((r) => r.end),
    [1000, 2000, 3000],
  )
  assert.throws(() => addDataStage(next, pair.schedule, { end: 3000, resolution: 1280, newSource: false }))
  assert.throws(() => addDataStage(w, task, { end: 999, total: 999, resolution: 768, newSource: false }))
  assert.throws(() =>
    connect(
      flow,
      { node: pair.schedule.id, side: 'out', id: 'scheduled_data' },
      { node: pair.stage.id, side: 'in', id: 'data' },
      offline.capabilities.nodes,
    ),
  )
})

test('schedule sorts by absolute update even when imported, short trials cover every phase', () => {
  const w = example()
  const task = node(w, 'train')!
  const proc = node(w, 'dataset')!
  proc.params = { 'data.resolutions': [1024, 1280] }
  task.params = { 'training.max_epochs': 50 }
  const result = addDataStage(w, task, { end: 1000, resolution: 768, total: 2000, newSource: false })
  assert.equal('data.resolutions' in result.processor.params, false)
  const flow = { ...w, ...result.change, edges: [...result.change.edges].reverse() }
  assert.deepEqual(
    dataStages(flow, result.schedule).map((r) => r.stage.params[endStep]),
    [1000, 2000],
  )
  const active = appendStage(flow, node(flow, 'train')!)!
  assert.deepEqual(active.stage.params, { 'training.max_steps': 2000 })
  const combined = { ...flow, ...active.change }
  assert.equal(trialPlan(combined, 'train').stages, 2)
  const trial = trialCopy(combined, 'train', { steps: 2 })
  assert.deepEqual(
    dataStages(trial, scheduleFor(trial, node(trial, 'train')!)).map((r) => r.end),
    [2, 4],
  )
  assert.deepEqual(
    modelChain(trial, 'train').stages.map((s) => s.params['training.max_steps']),
    [4],
  )
  assert.deepEqual(
    dataStages(flow, result.schedule).map((r) => r.end),
    [1000, 2000],
  )
})

test('epoch events obey cutoffs and resumed prefixes with changing microbatch counts', () => {
  const data_stages = [
    { start: 1, end: 3, steps_per_epoch: 2, epoch_offset: 0, total_epochs: 2 },
    { start: 4, end: 11, steps_per_epoch: 3, epoch_offset: 2, total_epochs: 3 },
    { start: 12, end: 19, steps_per_epoch: 4, epoch_offset: 5, total_epochs: 2 },
  ]
  const plan = { data_stages, total_steps: 19, steps_per_epoch: 2 } as Plan
  const ends = [2, 3, 6, 9, 11, 15, 19]
  assert.deepEqual(
    ends.map((_, i) => epochEnd(plan, i + 1)),
    ends,
  )
  for (let step = 1; step <= 19; step++)
    assert.equal(epochAt(plan, step), ends.findIndex((end) => end >= step) + 1)
  for (let every = 1; every <= 8; every++) {
    const marks = ends.filter((_, i) => (i + 1) % every === 0)
    for (let start = 0; start < 19; start++) {
      const expected = marks.filter((s) => s > start)
      assert.equal(nextEpochEvent(data_stages, start, every), expected[0] ?? Infinity)
      const calendar: Timeline = {
        start,
        end: 19,
        per: 2,
        minutes: 0,
        rates: [],
        sections: [],
        lanes: {},
        data_stages,
      }
      const lane = {
        steps: 0,
        epochs: every,
        initial: false,
        final: expected.includes(19),
        count: expected.length,
        copies: 1,
      }
      assert.equal(nextEvent(calendar, lane, start), expected[0])
      assert.deepEqual(eventMarks(calendar, lane), expected)
    }
  }
})
