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

const speedTitle = 'MOSS 16 GB · INT8 测速'

// Keep the memory-first template independent of the opt-in training benchmark.
function preset(speed = false) {
  const w = example()
  w.name = speed ? speedTitle : 'MOSS 16 GB · 1024'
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
  if (speed) {
    // The benchmark matches the measured 76-example workload. A 1040 area
    // limit preserves the two 672x1568 buckets without changing the images.
    const overrides: Record<string, Params> = {
      dataset: { 'data.resolution': 1040 },
      adapter: {
        'lora.blocks': Array.from({ length: 32 }, (_, i) => i + 10),
        'lora.rank': 32,
        'lora.alpha': 128,
      },
      optimizer: { 'training.learning_rate': 0.00005, 'training.warmup_steps': 8 },
      runtime: {
        'runtime.device': 'cuda',
        'runtime.compute_mode': 'fast_int8',
        'runtime.offload_blocks': 36,
        'runtime.activation_offload': false,
        'training.gradient_checkpointing': true,
      },
      train: {
        'training.max_steps': 152,
        'training.seed': 0,
        'training.gradient_accumulation_steps': 1,
        'training.ema_window': 0.1,
        'training.ema_device': 'device',
      },
      output: { 'output.name': 'moss-int8-speed', 'training.save_every': 76 },
    }
    w.nodes = w.nodes.filter((n) => n.kind !== 'sample')
    for (const n of w.nodes) Object.assign(n.params, overrides[n.kind])
  }
  const ports = speed ? ['optimizer', 'runtime'] : ['optimizer', 'runtime', 'sample']
  for (const port of ports) w.edges.push(link(port, 'train', port))
  return { ...w, nodes: layout(w) }
}

function componentTemplate() {
  const w = example()
  w.name = 'MOSS 分件训练'
  for (const k of ['dit', 'text_encoder', 'tokenizer', 'vae']) {
    w.nodes.push(newBlock(k, 0, 0, {}, k))
    w.edges.push(link(k, 'model', k))
  }
  return { ...w, nodes: layout(w) }
}

function previewTemplate() {
  const w = blank('数据处理与预览')
  w.nodes = [
    newBlock('caption', 0, 0, { 'data.caption_format': 'text' }, 'caption'),
    newBlock('augment', 0, 0, { 'data.flip': true }, 'augment'),
    newBlock('subset', 0, 0, {}, 'subset'),
    newBlock('buckets', 0, 0, { 'data.resolution': 1024, 'data.buckets': true }, 'buckets'),
    newBlock('dataset', 0, 0, {}, 'dataset'),
    newBlock('preview', 0, 0, {}, 'preview'),
  ]
  w.edges = [
    link('caption', 'subset', 'caption'),
    link('augment', 'subset', 'augment'),
    link('subset', 'dataset', 'subset'),
    link('buckets', 'dataset', 'buckets'),
    link('dataset', 'preview', 'data'),
  ]
  return { ...w, nodes: layout(w) }
}
function strategyTemplate() {
  const w = example()
  w.name = 'MOSS 损失与时间步'
  w.nodes.push(
    newBlock('noise', 0, 0, { 'training.timestep': 'moss' }, 'noise'),
    newBlock('loss', 0, 0, { 'training.loss': 'huber', 'training.huber_delta': 0.25 }, 'loss'),
    newBlock('ema', 0, 0, { 'training.ema_window': 0.1 }, 'ema'),
  )
  for (const k of ['noise', 'loss', 'ema']) w.edges.push(link(k, 'train', k))
  return { ...w, nodes: layout(w) }
}

function newLoRA() {
  const w = example()
  w.name = '新建 LoRA · 分层训练'
  const adapter = w.nodes.find((n) => n.kind === 'adapter')!
  adapter.kind = 'new_lora'
  adapter.params = { 'lora.rank': 32, 'lora.alpha': 128 }
  w.nodes.push(
    newBlock(
      'layers',
      0,
      0,
      { 'lora.blocks': Array.from({ length: 32 }, (_, i) => i + 10), 'lora.targets': 'attention' },
      'layers',
    ),
    newBlock(
      'batch',
      0,
      0,
      { 'training.batch_size': 1, 'training.gradient_accumulation_steps': 1 },
      'batch',
    ),
  )
  w.edges.push(link('layers', adapter.id, 'layers'), link('batch', 'train', 'batch'))
  return { ...w, nodes: layout(w) }
}

function groupedLoRA() {
  const w = example()
  w.name = '分组 LoRA · ATTN 与 FFN'
  const adapter = w.nodes.find((n) => n.kind === 'adapter')!
  adapter.kind = 'new_lora'
  adapter.params = { 'lora.rank': 16, 'lora.alpha': 32, 'lora.up_lr_ratio': 2 }
  for (const [key, title, rank, rate] of [
    ['attention', '注意力 · ATTN', 16, 0.00003],
    ['ffn', '前馈 · FFN', 8, 0.00002],
  ] as const) {
    const n = newBlock(
      'layer_group',
      0,
      0,
      {
        'lora.targets': key,
        'lora.rank': rank,
        'lora.alpha': rank * 2,
        'training.learning_rate': rate,
      },
      key,
    )
    n.label = title
    w.nodes.push(n)
    w.edges.push(link(n.id, adapter.id, 'group'))
  }
  return { ...w, nodes: layout(w) }
}

function budgetTemplate() {
  const w = example()
  w.name = '批次规划 · Token 预算'
  w.nodes.push(
    newBlock(
      'batch',
      0,
      0,
      {
        'training.batch_size': 4,
        'training.gradient_accumulation_steps': 2,
        'training.max_batch_tokens': 8192,
        'training.dynamic_batch_size': true,
        'training.token_bucketing': true,
      },
      'batch',
    ),
    newBlock('statistics', 0, 0, {}, 'statistics'),
    newBlock('plan_preview', 0, 0, {}, 'plan_preview'),
  )
  w.edges.push(
    link('batch', 'train', 'batch'),
    link('batch', 'statistics', 'batch'),
    link('model', 'statistics', 'base'),
    link('dataset', 'statistics', 'data'),
    link('train', 'plan_preview', 'metrics'),
  )
  return { ...w, nodes: layout(w) }
}

export function experimentTemplate() {
  const w = blank('实验对比 · Rank 与验证集')
  w.target = 'train-a'
  w.nodes = [
    newBlock('model', 0, 0, { 'components.base_model': 'moss_image_base' }, 'model'),
    newBlock('subset', 0, 0, {}, 'subset'),
    newBlock(
      'validation',
      0,
      0,
      { 'data.validation_split': 0.2, 'data.validation_every': 5, 'data.validation_seed': 42 },
      'validation',
    ),
    newBlock('dataset', 0, 0, {}, 'dataset'),
    newBlock('grad_monitor', 0, 0, { 'training.gradient_every': 5 }, 'grad_monitor'),
    newBlock('comparison', 0, 0, {}, 'comparison'),
  ]
  w.edges.push(link('subset', 'dataset', 'subset'), link('validation', 'dataset', 'validation'))
  for (const [tag, rank] of [
    ['a', 8],
    ['b', 16],
  ] as const) {
    const task = 'train-' + tag,
      algo = 'lora-' + tag,
      output = 'output-' + tag
    w.nodes.push(
      newBlock('new_lora', 0, 0, { 'lora.rank': rank, 'lora.alpha': rank }, algo),
      newBlock('output', 0, 0, { 'output.name': 'moss-rank-' + rank }, output),
      {
        ...newBlock('train', 0, 0, { 'training.max_steps': 20, 'training.seed': 42 }, task),
        label: tag.toUpperCase() + ' · Rank ' + rank,
      },
    )
    w.edges.push(
      link('model', algo, 'base'),
      link(algo, task, 'adapted'),
      link('dataset', task, 'data'),
      link(output, task, 'output'),
      link('grad_monitor', task, 'grad_monitor'),
      link(task, 'comparison', 'metrics'),
    )
  }
  return { ...w, nodes: layout(w) }
}

const animaTitle = 'Anima Base · 分层 LoRA'
const kreaTitle = 'Krea 2 RAW · 16 GB'
function familyTemplate(base: 'anima' | 'krea2') {
  const w = example()
  w.name = base === 'anima' ? animaTitle : kreaTitle
  const options: Record<string, Params> = {
    model: { 'components.base_model': base, 'model.offline': true },
    dataset: { 'data.resolution': 1024 },
    train: { 'training.max_steps': 20 },
    output: { 'output.name': base + '-study', 'training.save_every': 10 },
  }
  for (const n of w.nodes) {
    if (n.kind === 'adapter') {
      n.kind = 'new_lora'
      n.params = {}
    } else if (options[n.kind]) n.params = options[n.kind]
  }
  const runtime: Params = {
    'runtime.auto_offload': true,
    'runtime.compute_mode': base === 'anima' ? 'fast_bf16' : 'fast_int8',
    'runtime.prefetch_batches': 2,
    'runtime.vae_tiling': true,
  }
  if (base === 'krea2') {
    runtime['runtime.base_storage'] = 'int8'
    runtime['runtime.train_reserve_gib'] = 6
  }
  w.nodes.push(
    newBlock('layers', 0, 0, { 'lora.targets': 'attention' }, 'layers'),
    newBlock('runtime', 0, 0, runtime, 'runtime'),
    newBlock('optimizer', 0, 0, {}, 'optimizer'),
    { ...newBlock('batch', 0, 0, {}, 'batch'), folded: true },
  )
  w.edges.push(
    link('layers', 'adapter', 'layers'),
    link('runtime', 'train', 'runtime'),
    link('optimizer', 'train', 'optimizer'),
    link('batch', 'train', 'batch'),
  )
  return { ...w, nodes: layout(w) }
}

export const templates: {
  title: string
  summary: string
  create: () => Workflow
  requires?: string
  profiles?: string[]
}[] = [
  { title: 'MOSS 单任务', summary: '从六个已连好的节点开始，适合首次训练 MOSS LoRA。', create: example },
  {
    title: animaTitle,
    summary: '使用 Anima Base 的层与投影设置，按需调节 LoRA 训练范围。',
    create: () => familyTemplate('anima'),
    requires: 'model_projections',
    profiles: ['anima/lora'],
  },
  {
    title: kreaTitle,
    summary: '使用 Krea 2 RAW，本地选取模型后核对显存与精度设置。',
    create: () => familyTemplate('krea2'),
    requires: 'model_projections',
    profiles: ['krea2/lora'],
  },
  {
    title: 'MOSS 16 GB · 1024',
    summary: '面向 16 GB 显存的 MOSS 配置，按 1024 分辨率起步。',
    create: preset,
  },
  {
    title: speedTitle,
    summary: '在同一数据集上测试 INT8 配置，比较训练速度和占用。',
    create: () => preset(true),
  },
  {
    title: 'LoRA 与 LoKr 对照',
    summary: '两个训练分支共用数据，分别提交 LoRA 与 LoKr 后比较。',
    create: compareTemplate,
    profiles: ['moss_image_base/lora', 'moss_image_base/lokr'],
  },
  {
    title: '从已有保存点继续',
    summary: '接入完整保存点，保留优化器与训练进度。只持有权重时请用权重初始化。',
    create: continueTemplate,
  },
  {
    title: 'MOSS 分件训练',
    summary: '分别指定 DiT、文本编码器、分词器和 VAE，适合模型分散在多个位置的情况。',
    create: componentTemplate,
    requires: 'modules',
  },
  {
    title: '数据处理与预览',
    summary: '先看图片裁剪、增强、分桶和文本标签效果。此模板只预览数据。',
    create: previewTemplate,
    requires: 'preview',
    profiles: [],
  },
  {
    title: 'MOSS 损失与时间步',
    summary: '独立调节损失、时间步等训练策略，适合比较不同训练配置。',
    create: strategyTemplate,
    requires: 'modules',
  },
  {
    title: '新建 LoRA · 分层训练',
    summary: '设置秩、初始化方式和参与训练的层，控制微调范围。',
    create: newLoRA,
    requires: 'lora_design',
  },
  {
    title: '分组 LoRA · ATTN 与 FFN',
    summary: '分别设置注意力与前馈网络的秩和学习率。',
    create: groupedLoRA,
    requires: 'layer_groups',
  },
  {
    title: '批次规划 · Token 预算',
    summary: '根据分辨率和 Token 预算安排每批图片数，并预览训练计划。',
    create: budgetTemplate,
    requires: 'batch_planning',
  },
  {
    title: '实验对比 · Rank 与验证集',
    summary: '共用验证数据和底模，分两次训练比较不同秩下的表现。',
    create: experimentTemplate,
    requires: 'experiments',
  },
]
export function availableTemplates(features: string[], catalogs?: Record<string, unknown>) {
  return templates.filter(
    (t) =>
      (!t.requires || features.includes(t.requires)) &&
      (!catalogs || (t.profiles ?? ['moss_image_base/lora']).every((id) => Object.hasOwn(catalogs, id))),
  )
}
