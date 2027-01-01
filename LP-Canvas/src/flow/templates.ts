import { layout } from './visual.ts'
import { blank, example, link, newBlock } from './graph.ts'
import type { Params, Workflow } from './types.ts'

export function compareTemplate() {
  const w = blank('LoRA 与 LoKr 对照')
  w.target = 'train-a'
  w.nodes = [
    newBlock('model', 0, 222, { 'components.base_model': 'moss_image_base' }, 'model'),
    newBlock('subset', 0, 428, {}, 'subset'),
    newBlock('dataset', 330, 428, {}, 'dataset'),
    newBlock(
      'sample',
      330,
      642,
      {
        'sample.prompts': ['an orange grid on a pale blue background'],
        'sample.every_steps': 10,
        'sample.at_end': true,
      },
      'sample',
    ),
  ]
  w.edges.push(link('subset', 'dataset', 'subset'))
  for (const [tag, method, y] of [
    ['a', 'lora', 0],
    ['b', 'lokr', 665],
  ] as const) {
    const name = tag === 'a' ? 'A · LoRA' : 'B · LoKr'
    const t = 'train-' + tag,
      adapter = 'adapter-' + tag,
      output = 'output-' + tag
    w.nodes.push(
      newBlock('adapter', 330, tag === 'a' ? 222 : 888, { 'components.adapter': method }, adapter),
      newBlock('output', 330, tag === 'a' ? 0 : 1100, { 'output.name': 'moss-' + method }, output),
      {
        ...newBlock('train', 765, y + 72, { 'training.max_steps': 20, 'training.seed': 42 }, t),
        label: name,
      },
    )
    w.edges.push(
      link('model', adapter, 'base'),
      link(adapter, t, 'adapted'),
      link('dataset', t, 'data'),
      link('sample', t, 'sample'),
      link(output, t, 'output'),
    )
    for (const [i, kind, port] of [
      [0, 'chart', 'metrics'],
      [1, 'gallery', 'previews'],
      [2, 'artifacts', 'artifacts'],
    ] as const) {
      w.nodes.push(newBlock(kind, 1130, y + i * 205, {}, kind + '-' + tag))
      w.edges.push(link(t, kind + '-' + tag, port))
    }
  }
  return w
}
function continueTemplate() {
  const w = example()
  w.name = '从已有保存点继续'
  w.nodes.push(newBlock('state', 310, 700, {}, 'state'))
  w.edges.push(link('state', 'train', 'initial', 'state'))
  return w
}

function preset() {
  const w = example()
  w.name = 'MOSS 16 GB · 1024'
  const options: Record<string, Params> = {
    model: { 'model.offline': true },
    subset: { 'data.caption_format': 'text' },
    dataset: { 'data.resolution': 1024, 'data.buckets': true, 'data.max_tokens': 0 },
    adapter: { 'lora.rank': 16, 'lora.alpha': 16, 'lora.targets': 'all' },
    output: { 'output.name': 'demo', 'training.save_every': 10 },
    train: {
      'training.max_steps': 20,
      'training.seed': 42,
      'training.gradient_accumulation_steps': 2,
      'training.batch_size': 1,
    },
  }
  for (const n of w.nodes) Object.assign(n.params, options[n.kind])
  w.nodes.push(
    newBlock(
      'optimizer',
      0,
      0,
      {
        'training.optimizer': 'adamw',
        'training.learning_rate': 0.0001,
        'training.schedule': 'cosine',
        'training.warmup_steps': 2,
        'training.min_lr_ratio': 0.1,
      },
      'optimizer',
    ),
    newBlock(
      'runtime',
      0,
      0,
      {
        'training.precision': 'bf16',
        'runtime.activation_offload': true,
        'runtime.auto_offload': true,
        'runtime.train_reserve_gib': 6,
        'runtime.vae_tiling': true,
        'runtime.ram_cache_mib': 256,
      },
      'runtime',
    ),
    newBlock(
      'sample',
      0,
      0,
      {
        'sample.prompts': ['an orange grid on a pale blue background'],
        'sample.negative_prompt': 'blurry, text, watermark, low quality',
        'sample.width': 768,
        'sample.height': 768,
        'sample.steps': 12,
        'sample.guidance': 3,
        'sample.every_steps': 10,
        'sample.at_end': true,
      },
      'sample',
    ),
  )
  for (const port of ['optimizer', 'runtime', 'sample']) w.edges.push(link(port, 'train', port))
  return { ...w, nodes: layout(w) }
}

export const templates: { title: string; create: () => Workflow }[] = [
  { title: 'MOSS 单任务', create: example },
  { title: 'MOSS 16 GB · 1024', create: preset },
  { title: 'LoRA 与 LoKr 对照', create: compareTemplate },
  { title: '从已有保存点继续', create: continueTemplate },
]
