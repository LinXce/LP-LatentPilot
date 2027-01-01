import { tx } from '../i18n/core.ts'
import { policies, policyHints } from './acceleration.ts'
import { branchCatalog, node, selection } from './graph.ts'
import { display } from './labels.ts'
import { ranges } from './layers.ts'
import { effective } from './modules.ts'
import { sliderChoices, sliderMode } from './slider.ts'
import type { Snapshot, Workflow } from './types.ts'

const strategies = ['auto', 'speed', 'memory'] as const
export type StarterOptions = {
  policy?: (typeof strategies)[number]
  direction?: (typeof sliderChoices)[number]['key']
}

// Only the primary single-task recipes use this preview. A new workflow carries
// ordinary node parameters, never a preset identifier or a second settings store.
export function starterPlan(source: Workflow, snapshot: Snapshot, options: StarterOptions = {}) {
  const { capabilities } = snapshot
  const { fields } = branchCatalog(source, node(source, 'train')!, snapshot)
  const [base] = selection(source)
  const slider = node(source, 'slider')
  const available = capabilities.nodes.runtime?.strategies ?? []
  const modes = strategies
    .filter((key) => available.includes(key))
    .map((key) => ({
      key,
      label: policies[key],
      hint: policyHints[key],
    }))
  const policy = modes.find((m) => m.key === options.policy)?.key ?? modes[0]?.key
  const directions = sliderChoices.filter((c) => fields[sliderMode]?.choices.includes(c.key))
  const direction = directions.find((c) => c.key === options.direction) ?? directions[0]
  const graph = {
    ...source,
    nodes: source.nodes.map((n) => {
      if (n.kind === 'runtime') return { ...n, acceleration: policy }
      if (n.kind === 'slider' && direction)
        return { ...n, params: { ...n.params, [sliderMode]: direction.key } }
      return n
    }),
  }
  // Use the same owners as the editor, including split layer nodes.
  const values = Object.assign(
    {},
    ...['adapter', 'dataset', 'train', 'optimizer', 'output', 'runtime'].map((id) =>
      effective(graph, node(graph, id)!, capabilities.nodes),
    ),
  ) as Record<string, unknown>
  const get = (key: string) => values[key] ?? fields[key]?.default
  const epochs = Number(get('training.max_epochs'))
  const interval = Number(get('training.save_every_epochs'))
  const blocks = get('lora.blocks')
  const ratio = Number(get('training.warmup_ratio'))
  const warmup = Number(get('training.warmup_steps'))
  const runtime = node(graph, 'runtime')!
  return {
    graph,
    base,
    localOnly: node(graph, 'model')?.params['model.offline'] === true,
    samplingOff: node(graph, 'sample')?.params['sample.enabled'] === false,
    policy,
    modes,
    direction: slider ? direction : undefined,
    directions,
    duration: epochs ? tx('{0} 轮', epochs) : tx('{0} 步', get('training.max_steps')),
    save: interval ? tx('每 {0} 轮保存', interval) : tx('每 {0} 步保存', get('training.save_every')),
    size: String(get('data.resolution')),
    scope:
      (Array.isArray(blocks) && blocks.length
        ? tx('第 {0} 层', ranges(blocks).replaceAll('-', '–'))
        : tx('全部层')) +
      '，' +
      display(get('lora.targets')),
    rank: 'Rank ' + get('lora.rank') + ' / Alpha ' + get('lora.alpha'),
    optimizer: display(get('training.optimizer')),
    rate: String(get('training.learning_rate')),
    warmup: ratio
      ? tx('预热 {0}%', Number((ratio * 100).toFixed(2)))
      : warmup
        ? tx('预热 {0} 步', warmup)
        : '',
    compute:
      runtime.params['runtime.compute_mode'] || !policy
        ? display(get('runtime.compute_mode'))
        : tx('由加速策略决定'),
  } as const
}
export type StarterPlan = ReturnType<typeof starterPlan>
