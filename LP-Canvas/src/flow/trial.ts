import { tx } from '../i18n/core.ts'
import { dataStages, endStep } from './dataStages.ts'
import { blank, link, modelChain, newBlock, node, readWorkflow, upstream } from './graph.ts'
import { outputNamePart } from './outputNames.ts'
import { effective } from './modules.ts'
import { promptList } from './promptRows.ts'
import type { Block, Params, PromptRow, Workflow } from './types.ts'
import { withValues } from './valueLinks.ts'
import { encodeWorkflow } from './workflowSize.ts'
import { layout } from './visual.ts'

export type TrialSettings = {
  steps: number
  sample?: PromptRow
  withoutState?: boolean
}

function branch(source: Workflow, target: string) {
  const ids = upstream(source, target)
  return source.nodes.filter((n) => ids.has(n.id))
}

export function trialPlan(source: Workflow, target: string) {
  const inputs = branch(source, target)
  const { stages } = modelChain(source, target)
  const data = dataStages(
    source,
    inputs.find((n) => n.kind === 'data_schedule'),
  )
  const sample = inputs.find((n) => n.kind === 'sample')
  const params = sample ? effective(source, sample) : {}
  const prompt = promptList(params['sample.prompts'])[0]
  const first =
    typeof prompt === 'object'
      ? prompt
      : {
          prompt: prompt ?? '',
          width: Number(params['sample.width'] || 512),
          height: Number(params['sample.height'] || 512),
        }
  return {
    staged: !!(stages.length || data.length),
    stages: Math.max(1, stages.length, data.length),
    state: inputs.some((n) => n.kind === 'state'),
    positiveOnly: !String(params['sample.negative_prompt'] ?? '').trim(),
    first,
    sampleSteps: Math.min(8, Number(params['sample.steps'] || 8)),
    params,
  }
}

// Shorten just this copied branch, including values supplied through shared pins.
// A constant schedule is well-defined even for a single update per stage.
function shorten(kind: string, params: Params, steps: number, staged: boolean) {
  const p = { ...params }
  if (kind === 'train' || kind === 'train_stage') {
    delete p['training.max_steps']
    delete p['training.max_epochs']
    if (!staged || kind === 'train_stage') p['training.max_steps'] = steps
  }
  if (kind === 'train_stage' || kind === 'optimizer') {
    for (const key of [
      'warmup_steps',
      'warmup_ratio',
      'warmup_start_ratio',
      'hold_steps',
      'lr_cycles',
      'lr_power',
      'min_lr_ratio',
    ]) {
      delete p['training.' + key]
    }
    p['training.schedule'] = 'constant'
  }
  if (kind === 'checkpoint') {
    Object.assign(p, {
      'training.checkpoint_every': 0,
      'training.checkpoint_every_epochs': 0,
      'training.checkpoint_minutes': 0,
      'training.checkpoint_at_end': true,
    })
  }
  if (kind === 'output') {
    delete p['output.directory']
    const name = outputNamePart(String(p['output.name'] ?? ''), 64) || 'lora'
    Object.assign(p, {
      'output.name': 'trial-' + name,
      'training.save_every': 0,
      'training.save_every_epochs': 0,
    })
  }
  return p
}

function addOutput(w: Workflow, kind: string, params: Params) {
  const added = newBlock(kind, 0, 0, params)
  w.nodes.push(added)
  w.edges.push(link(w.target, added.id, kind))
  return added
}

export function trialCopy(source: Workflow, target: string, options: TrialSettings) {
  const task = node(source, target)
  if (task?.kind !== 'train' || task.version !== 1) throw Error(tx('请先选择本次训练任务'))
  if (!Number.isSafeInteger(options.steps) || options.steps < 1 || options.steps > 4)
    throw Error(tx('每阶段试跑 1 到 4 步'))
  const plan = trialPlan(source, target)
  if (plan.state && !options.withoutState)
    throw Error(tx('严格续训无法缩短原计划。请确认仅在副本中移除续训起点。'))
  const inputs = branch(source, target)
  const output = inputs.filter((n) => n.kind === 'output')
  if (output.length !== 1) throw Error(tx('请先连接一个权重输出节点'))
  const w = blank(tx('{0} · 试跑', Array.from(source.name).slice(0, 64).join('')))
  w.target = target
  w.engine = source.engine
  w.canvas = source.canvas
  const exclude = new Set(['state', 'sample', 'prompts', 'warmup', 'schedule', 'value'])
  const changed = new Set(['train', 'train_stage', 'optimizer', 'checkpoint', 'output'])
  for (const n of inputs) {
    if (exclude.has(n.kind)) continue
    if (n.version !== 1) throw Error(tx('请先核对当前分支的节点版本'))
    const p = withValues(source, n)
    const copy: Block = {
      ...n,
      params: changed.has(n.kind) ? shorten(n.kind, p, options.steps, plan.staged) : p,
    }
    delete copy.group
    delete copy.bundle
    w.nodes.push(copy)
  }
  // Never let the original absolute dataset end points turn a short trial
  // into a full run. Cover each data and model window at least once.
  const data = dataStages(
    source,
    inputs.find((n) => n.kind === 'data_schedule'),
  )
  if (data.length) {
    const total = plan.stages * options.steps
    data.forEach((row, index) => {
      const stage = node(w, row.stage.id)!
      stage.params = { [endStep]: Math.floor(((index + 1) * total) / data.length) }
      delete stage.inactive
    })
    const { stages } = modelChain(source, target)
    stages.forEach((row, i) => {
      node(w, row.id)!.params['training.max_steps'] =
        Math.floor(((i + 1) * total) / stages.length) - Math.floor((i * total) / stages.length)
    })
    if (!stages.length) node(w, target)!.params['training.max_steps'] = total
  }
  const kept = new Set(w.nodes.map((n) => n.id))
  w.edges = source.edges.filter((e) => kept.has(e.source) && kept.has(e.target))
  if (!w.nodes.some((n) => n.kind === 'checkpoint')) {
    addOutput(w, 'checkpoint', shorten('checkpoint', {}, options.steps, false))
  }
  if (options.sample) {
    const { prompt, width, height } = options.sample
    if (!prompt.trim() || prompt.includes('\0')) throw Error(tx('请填写一条采样提示词'))
    const params = { ...plan.params }
    // Some chat templates encode an empty negative prompt as zero tokens.
    // A positive-only trial can skip that pass and still exercise image decoding.
    if (plan.positiveOnly) params['sample.guidance'] = 1
    const prompts: Params = { 'sample.prompts': [{ prompt: prompt.trim(), width, height }] }
    for (const key of ['sample.negative_prompt', 'sample.seed']) {
      if (key in params) prompts[key] = params[key]
      delete params[key]
    }
    // The user explicitly opted into a single image for this trial, independently of the source run.
    for (const key of ['sample.enabled', 'sample.prompts', 'sample.width', 'sample.height'])
      delete params[key]
    const sample = addOutput(w, 'sample', {
      ...params,
      'sample.at_start': false,
      'sample.at_end': true,
      'sample.steps': plan.sampleSteps,
      'sample.every_steps': 0,
      'sample.every_epochs': 0,
    })
    const entry = newBlock('prompts', 0, 0, prompts)
    w.nodes.push(entry)
    w.edges.push(link(entry.id, sample.id, 'prompts'))
  }
  w.nodes = layout(w)
  return readWorkflow(encodeWorkflow(w))
}
