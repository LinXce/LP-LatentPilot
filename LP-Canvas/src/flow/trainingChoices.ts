import { isAdapter } from './methods.ts'
import { engineMessage } from '../i18n/engine.ts'
import { tx } from '../i18n/core.ts'
import type { Params, Snapshot, Value, Workflow } from './types.ts'
import type { Snapshot as RunSnapshot } from '../run/protocol.ts'
import { branchIndex } from './branches.ts'
import { effective } from './modules.ts'
import { hasRecipe, sliderTemplate, trainingTemplate } from './trainingTemplates.ts'
import { branchCatalog, readWorkflow, selection } from './graph.ts'
import { enabled } from './conditional.ts'
import { durationKey, epochs, steps } from './duration.ts'
import { warmupKey, warmupRatio, warmupSteps } from './warmup.ts'
import { display } from './labels.ts'
import { ranges } from './layers.ts'
import { branchHosts, reuseSettings, strategyKey, type ReuseSetting } from './reuseSettings.ts'
import { prepareSettings, type ReusePlan, type ReuseChange } from './trainingReuse.ts'
import { parameterValue } from './parameterInfo.ts'
import { projectionSetting } from './projectionFix.ts'

export interface TrainingPrecedent {
  id: string
  name: string
  steps: number
  optimizer: string
  snapshot_digest?: string
  created?: number
  starred?: boolean
  lr?: number
  rank?: number
  alpha?: number
}

export interface ChoiceContext {
  target: string
  base: string
  adapter: string
  machine?: { name: string; total_mib: number } | null
  budget_mib: number
  formats: Record<string, number>
  depth?: number | null
  previous?: TrainingPrecedent | null
  matches?: TrainingPrecedent[]
  optimizer: string
  adjustment?: boolean
  values: Params
  reasons: string[]
}

const reusable = new Set(['optimizer', 'lr', 'rank', 'layers', 'batch', 'duration'])
const hardwareKeys = new Set([
  'training.precision',
  'runtime.compute_mode',
  'runtime.base_storage',
  'runtime.auto_offload',
  strategyKey,
])
const same = () => tx('与当前设置一致')
type Suggestions = ReuseSetting['values']

function recipe(w: Workflow, catalog: Snapshot, facts?: ChoiceContext) {
  const { task, host, byKind } = branchHosts(w)
  const [base, method] = selection(w, task)
  const { fields } = branchCatalog(w, task, catalog)
  if (!hasRecipe(base) || !isAdapter(method) || !catalog.catalogs[base + '/' + method])
    throw Error(tx('当前底模或算法没有对应的配置参考'))
  const specs = catalog.capabilities.nodes
  const params = (kind: string): Params => {
    const n = host(kind)
    return n ? effective(w, n, specs) : {}
  }
  const adapter = params('adapter'),
    train = params('train'),
    opt = params('optimizer')
  const slider = !!host('slider')
  const trial = Number(train[steps]) > 0 && Number(train[steps]) <= 20 && durationKey(train) === steps
  const source = slider ? sliderTemplate(base) : trainingTemplate(base, trial ? '快速试训' : '常规训练')
  const template = source.create()
  const recipeHosts = branchHosts(template)
  // The LoRA recipes express model-specific conventions. Other algorithms
  // use their own defaults from the installed catalog.
  const get = (kind: string, key: string): Value => {
    const n = recipeHosts.host(kind)
    const fromRecipe = method === 'lora' && n ? effective(template, n, specs)[key] : undefined
    return fromRecipe ?? fields[key]?.default
  }
  const options: ReuseSetting[] = []
  const add = (
    id: string,
    title: string,
    kind: string,
    values: Suggestions,
    note: string,
    reason?: string,
  ) => {
    // When the choice makes a dependent setting inactive, show the removal
    // in the diff; the normal apply path parks it in the owner's draft.
    const current = params(kind)
    const next = { ...current }
    for (const [key, value] of Object.entries(values)) {
      if (value === undefined) delete next[key]
      else next[key] = value
    }
    for (const key of Object.keys(current)) {
      if (!(key in values) && enabled(key, current, kind, fields) && !enabled(key, next, kind, fields))
        values[key] = undefined
    }
    options.push({ id, title, host: kind, values, note, reason })
  }
  const staged = byKind('train_stage').length > 0
  const structure = byKind('weights').length
    ? tx('已有初始化权重，保留其结构')
    : byKind('layer_group').length ||
        (Array.isArray(adapter['lora.block_ranks']) && adapter['lora.block_ranks'].length)
      ? tx('保留分层和逐层 Rank 设置')
      : adapter['lora.dora']
        ? tx('保留 DoRA 结构')
        : facts?.depth &&
            facts.depth !==
              catalog.capabilities.components.base_models?.find((m) => m.id === base)?.projections?.depth
          ? tx('实际层数与模板不同，保留已有结构')
          : undefined
  if (method === 'lora') {
    const rank = get('adapter', 'lora.rank'),
      alpha = get('adapter', 'lora.alpha')
    add(
      'rank',
      tx('Rank 与 Alpha'),
      'adapter',
      { 'lora.rank': rank, 'lora.alpha': alpha },
      'Rank ' + rank + ' / Alpha ' + alpha,
      structure,
    )
    const blocks = get('adapter', 'lora.blocks') as number[]
    const targets = get('adapter', 'lora.targets')
    add(
      'layers',
      tx('训练层与投影'),
      'adapter',
      { 'lora.targets': targets, 'lora.blocks': blocks },
      (blocks?.length ? tx('第 {0} 层', ranges(blocks)) : tx('全部层')) + ' · ' + display(targets),
      structure || (staged ? tx('训练阶段已指定范围') : undefined),
    )
  }
  const optimizer = facts?.optimizer ?? fields['training.optimizer'].default
  const original = opt['training.optimizer'] ?? fields['training.optimizer'].default
  const rate = get('optimizer', 'training.learning_rate'),
    schedule = get('optimizer', 'training.schedule')
  const lr: Suggestions = {
    'training.optimizer': optimizer,
    'training.learning_rate': rate,
    'training.schedule': schedule,
  }
  const recipeOpt = recipeHosts.host('optimizer')
  const unit = warmupKey(recipeOpt ? effective(template, recipeOpt, specs) : {})
  const warmup = Number(train[steps]) === 1 && unit === warmupSteps ? 0 : get('optimizer', unit)
  lr[unit] = warmup
  lr[unit === warmupRatio ? warmupSteps : warmupRatio] = undefined
  const hint = warmup
    ? tx(
        ' · 预热 {0}',
        unit === warmupRatio ? Number((Number(warmup) * 100).toFixed(2)) + '%' : tx('{0} 步', warmup),
      )
    : ''
  add(
    'learning',
    tx('优化器与学习率'),
    'optimizer',
    lr,
    display(optimizer) + ' · ' + rate + ' · ' + display(schedule) + hint,
    staged
      ? tx('训练阶段已单独设置学习率')
      : original === 'prodigy'
        ? tx('当前采用 Prodigy 倍率，保留手动设置')
        : undefined,
  )
  const batch = get('train', 'training.batch_size'),
    accum = get('train', 'training.gradient_accumulation_steps')
  add(
    'batch',
    tx('批次与梯度累积'),
    'train',
    { 'training.batch_size': batch, 'training.gradient_accumulation_steps': accum },
    tx('单批 {0} 张 · 累积 {1} 次', batch, accum),
    train['training.dynamic_batch_size'] ? tx('保留动态批次') : undefined,
  )
  const rounds = Number(get('train', epochs))
  const length = get('train', steps)
  add(
    'duration',
    tx('训练时长'),
    'train',
    { [epochs]: rounds || undefined, [steps]: rounds ? undefined : length },
    rounds ? tx('{0} 轮', rounds) : tx('{0} 步', length),
    byKind('data_schedule').length
      ? tx('数据集排布已指定时长')
      : staged
        ? tx('训练阶段已指定时长')
        : undefined,
  )
  return {
    options,
    title: method === 'lora' ? source.title : tx('{0} · {1} 引擎默认值', display(base), display(method)),
  }
}

export function chooseSettings(
  w: Workflow,
  catalog: Snapshot,
  facts?: ChoiceContext,
  previous?: RunSnapshot,
) {
  const { task, byKind, host } = branchHosts(w)
  if (byKind('state').length) throw Error(tx('完整续训需保留原配置，不提供自动选参'))
  const [base, method] = selection(w, task)
  if (facts && (facts.target !== w.target || facts.base !== base || facts.adapter !== method))
    throw Error(tx('训练目标已变化，请重新选参'))
  let { options, title } = recipe(w, catalog, facts)
  if (previous) {
    const source = readWorkflow(JSON.stringify(previous.flow))
    source.target = previous.target
    const [oldBase, oldMethod] = selection(source, branchHosts(source).task)
    if (!facts?.previous || base !== oldBase || method !== oldMethod)
      throw Error(tx('历史记录与当前目标不匹配，请重新选参'))
    options = reuseSettings(source, previous, w, catalog).filter((o) => reusable.has(o.id))
    for (const option of options) if (option.id === 'duration') option.title = tx('训练时长')
    title = tx('{0} · {1} 步', facts.previous.name, facts.previous.steps)
  }
  if (facts?.adjustment) {
    options.unshift({
      ...projectionSetting(w, catalog, facts.values),
      note: facts.reasons.map((reason) => engineMessage(reason)).join(' '),
    })
  } else if (facts && Object.keys(facts.values).length) {
    const values = { ...facts.values }
    if (Object.keys(values).some((k) => !hardwareKeys.has(k)))
      throw Error(tx('引擎提供了未知的加速选项，请核对引擎版本'))
    const runtime = host('runtime')
    const current = runtime ? effective(w, runtime, catalog.capabilities.nodes) : {}
    const trial = { ...current, ...values }
    const conflicts = Object.keys(current).some(
      (k) => !enabled(k, trial, 'runtime') && enabled(k, current, 'runtime'),
    )
    options.unshift({
      id: 'hardware',
      title: tx('计算与底模存储'),
      host: 'runtime',
      values,
      note: facts.reasons.map((reason) => engineMessage(reason)).join(' '),
      reason: conflicts ? tx('保留手动指定的算子，切换计算模式前请先核对算子设置') : undefined,
    })
  }
  const plan = prepareSettings(w, catalog, options)
  const explicit = specified(plan)
  if (facts?.adjustment) explicit.add('hardware')
  const unchanged = plan.options.filter((o) => o.reason === same())
  const choices = plan.options
    .filter((o) => o.reason !== same())
    .map((o) => ({
      ...o,
      rows: visibleChanges(plan, o.changes),
    }))
  const picked = choices.filter(
    (o) => !o.reason && !explicit.has(o.id) && o.id !== 'duration' && o.id !== 'batch',
  )
  return { plan, title, choices, unchanged, explicit, picked: new Set(picked.map((o) => o.id)) }
}

// A unit switch edits two serialized fields but has one meaning in the editor.
function visibleChanges(plan: ReusePlan, changes: ReuseChange[]) {
  const w = plan.original,
    { task, host } = branchHosts(w)
  const fields = branchCatalog(w, task, plan.catalog).fields
  const value = (kind: string) => {
    const block = host(kind)
    return block ? effective(w, block, plan.catalog.capabilities.nodes) : {}
  }
  const pairs = [
    { title: tx('训练总量'), kind: 'train', keys: [epochs, steps], active: durationKey },
    { title: tx('学习率预热'), kind: 'optimizer', keys: [warmupRatio, warmupSteps], active: warmupKey },
  ]
  return changes.flatMap((c) => {
    const pair = pairs.find((p) => p.keys.includes(c.key))
    if (!pair) return [c]
    const group = changes.filter((v) => pair.keys.includes(v.key))
    if (group[0] !== c) return []
    const current = value(pair.kind)
    const next = { ...current }
    for (const change of group) {
      if (change.value === undefined) delete next[change.key]
      else next[change.key] = change.value
    }
    const show = (params: Params) => {
      const k = pair.active(params)
      const v = params[k] ?? fields[k].default
      if (k === warmupSteps && v) return tx('{0} 步', v)
      if (k === warmupRatio && v) return Number((Number(v) * 100).toFixed(5)) + '%'
      return parameterValue(k, fields[k], v, tx('关闭'))
    }
    return [{ ...c, title: pair.title, before: show(current), after: show(next) }]
  })
}

function specified(plan: ReusePlan) {
  const existing = branchIndex(plan.original).byId
  return new Set(
    plan.options
      .filter((o) =>
        o.changes.some((c) => {
          const block = existing.get(c.owner)
          if (!block) return false
          if (c.key === strategyKey) return block.acceleration !== undefined
          return Object.hasOwn(block.params, c.key) || Object.hasOwn(block.inactive ?? {}, c.key)
        }),
      )
      .map((o) => o.id),
  )
}

export type ChoicePlan = ReturnType<typeof chooseSettings>
