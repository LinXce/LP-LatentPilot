import { tx } from '../i18n/core.ts'
import type { Block, Workflow } from './types.ts'
import type { Specs } from './modules.ts'
import { branchIndex, users } from './branches.ts'
import { upstream, newBlock } from './graph.ts'
import { freeColumnY, height, width } from './dimensions.ts'
import { sinks } from './outputLinks.ts'
import { label } from './labels.ts'

const sections = [
  [
    '模型与微调',
    'model',
    'dit',
    'text_encoder',
    'tokenizer',
    'vae',
    'adapter',
    'new_lora',
    'lora_init',
    'calibration',
    'layers',
    'layer_group',
    'weights',
    'state',
  ],
  [
    '训练数据',
    'subset',
    'slider',
    'caption',
    'augment',
    'dataset',
    'buckets',
    'validation',
    'data_stage',
    'data_schedule',
  ],
  [
    '训练策略',
    'train_stage',
    'train',
    'batch',
    'optimizer',
    'muon_kernel',
    'schedule',
    'warmup',
    'update_limits',
    'noise',
    'loss',
    'ema',
    'grad_monitor',
  ],
  [
    '运行与输出',
    'runtime',
    'precision',
    'dtypes',
    'kernels',
    'lora_kernel',
    'int8_kernel',
    'ffn_kernel',
    'attention_kernel',
    'norm_kernel',
    'transfer',
    'cache',
    'output',
    'checkpoint',
    'prompts',
    'sample',
  ],
  ['共享参数', 'value'],
]
const order = new Map(
  sections.flatMap(([section, ...kinds], i) =>
    kinds.map((kind, j) => [kind, { section, rank: i * 100 + j }] as const),
  ),
)
export function hasSettings(n: Block, specs: Specs) {
  return order.has(n.kind) && specs[n.kind]?.version === n.version
}

export function optionalSettings(w: Workflow, specs: Specs, task?: Block) {
  if (!task || task.kind !== 'train' || specs.train?.version !== task.version) return []
  const links = branchIndex(w).parents.get(task.id)
  return ['optimizer', 'runtime', 'sample', 'checkpoint'].filter(
    (kind) =>
      specs[kind]?.version === 1 &&
      (sinks.includes(kind) ? specs.train.outputs : specs.train.inputs).some(
        (p) => p.id === kind && !p.required && p.types.includes(kind),
      ) &&
      !links?.some((e) => e.port === kind),
  )
}

export function inputPosition(w: Workflow, task: Block, kind: string) {
  if (sinks.includes(kind)) {
    const x = task.x + width(task) + 90
    return { x, y: freeColumnY(w.nodes, newBlock(kind, x, task.y, {}, 'candidate')) }
  }
  // Follow existing input columns. New controls must not cover wires which
  // already span the free space between a dataset and the training task.
  const { byId, incoming } = branchIndex(w)
  const inputs = (incoming.get(task.id) ?? []).flatMap((e) => byId.get(e.source) ?? [])
  const column = inputs.find((n) => Math.abs(task.x - 306 - n.x) < 60)
  const x = column?.x ?? task.x - 306
  const y = Math.max(task.y, ...inputs.filter((n) => n.x < task.x).map((n) => n.y + height(n) + 30))
  return { x, y: freeColumnY(w.nodes, newBlock(kind, x, y, {}, 'candidate')) }
}
export function parameterSections(w: Workflow, specs: Specs, target: string, includeOthers: boolean) {
  const active = target ? upstream(w, target) : undefined
  const positions = new Map<string, number>()
  // Preserve the graph's input order for repeated datasets and LoRA groups.
  for (const [i, edge] of w.edges.entries()) {
    if ((!active || active.has(edge.target)) && !positions.has(edge.source)) positions.set(edge.source, i)
  }
  const title = (n: Block) => {
    if (n.label?.trim()) return n.label.trim()
    if (n.kind === 'value' && Object.keys(n.params).length) return label(Object.keys(n.params)[0])
    return specs[n.kind]?.title || n.kind
  }
  const names = new Map<string, number>()
  const rows = w.nodes
    .flatMap((node) => {
      const kind = order.get(node.kind)
      const inactive = !!active && !active.has(node.id)
      if (!kind || (inactive && !includeOthers) || specs[node.kind]?.version !== node.version) return []
      const name = title(node)
      names.set(name, (names.get(name) ?? 0) + 1)
      const shared = users(w, node.id).length
      const indexInList =
        node.kind === 'subset' || node.kind === 'layer_group' ? (positions.get(node.id) ?? Infinity) : 0
      return [
        { node, name, section: tx(kind.section), rank: kind.rank, position: indexInList, inactive, shared },
      ]
    })
    .sort((a, b) => a.rank - b.rank || a.position - b.position)
  const seen = new Map<string, number>()
  for (const row of rows) {
    const n = (seen.get(row.name) ?? 0) + 1
    seen.set(row.name, n)
    if ((names.get(row.name) ?? 0) > 1) row.name += ' ' + n
  }
  return rows
}
