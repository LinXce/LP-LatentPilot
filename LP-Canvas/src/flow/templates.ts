import { tx } from '../i18n/core.ts'
import {
  defaultWorkflow,
  preset,
  sampleTitle,
  speedTitle,
  trainingTemplate,
  sliderTemplate,
  smallExample,
  type Recipe,
} from './trainingTemplates.ts'
import { layout } from './visual.ts'
import { blank, example, link, newBlock, node, offline } from './graph.ts'
import { addDataStage } from './dataStages.ts'
import { display } from './labels.ts'
import type { Catalog } from './types.ts'

export function compareTemplate() {
  const w = blank(tx('LoRA 与 LoKr 对照'))
  w.target = 'train-a'
  w.nodes = [
    newBlock('model', 0, 204, { 'components.base_model': 'moss_image_base' }, 'model'),
    newBlock('subset', 0, 428, { 'data.caption_format': 'auto' }, 'subset'),
    newBlock('dataset', 330, 428, {}, 'dataset'),
    newBlock(
      'prompts',
      765,
      900,
      {
        'sample.prompts': [
          { prompt: 'an orange grid on a pale blue background', width: 1024, height: 1024 },
        ],
      },
      'prompts',
    ),
    newBlock(
      'sample',
      1130,
      900,
      {
        'sample.every_steps': 10,
        'sample.at_end': true,
      },
      'sample',
    ),
  ]
  w.edges.push(link('subset', 'dataset', 'subset'), link('prompts', 'sample', 'prompts'))
  for (const [tag, method, y] of [
    ['a', 'lora', 0],
    ['b', 'lokr', 1174],
  ] as const) {
    const name = tag === 'a' ? 'A · LoRA' : 'B · LoKr'
    const t = 'train-' + tag,
      adapter = 'adapter-' + tag,
      output = 'output-' + tag
    w.nodes.push(
      newBlock('adapter', 330, tag === 'a' ? 195 : 1070, { 'components.adapter': method }, adapter),
      newBlock('output', 1130, y, { 'output.name': 'moss-' + method }, output),
      {
        ...newBlock('train', 765, y + 72, { 'training.max_steps': 20, 'training.seed': 42 }, t),
        label: name,
      },
    )
    w.edges.push(
      link('model', adapter, 'base'),
      link(adapter, t, 'adapted'),
      link('dataset', t, 'data'),
      link(t, 'sample', 'sample'),
      link(t, output, 'output'),
    )
    for (const [i, kind, port] of [
      [0, 'chart', 'metrics'],
      [1, 'gallery', 'previews'],
      [2, 'artifacts', 'artifacts'],
    ] as const) {
      w.nodes.push(newBlock(kind, 1130, y + 274 + i * 206, {}, kind + '-' + tag))
      w.edges.push(link(t, kind + '-' + tag, port))
    }
  }
  return w
}
function continueTemplate() {
  const w = example()
  w.name = tx('从已有保存点继续')
  w.nodes.push(newBlock('state', 310, 700, {}, 'state'))
  w.edges.push(link('state', 'train', 'initial', 'state'))
  return { ...w, nodes: layout(w) }
}

function componentTemplate() {
  const w = example()
  w.name = tx('MOSS 分件训练')
  for (const k of ['dit', 'text_encoder', 'tokenizer', 'vae']) {
    w.nodes.push(newBlock(k, 0, 0, {}, k))
    w.edges.push(link(k, 'model', k))
  }
  return { ...w, nodes: layout(w) }
}

function stagedDataTemplate(mode: 'resolution' | 'datasets'): Recipe {
  const separate = mode === 'datasets'
  const title = separate ? tx('多数据集分阶段训练') : tx('渐进式分辨率训练')
  return {
    title,
    summary: separate
      ? tx('前 1000 步用数据集 A，后 1000 步用数据集 B。可分别调整分辨率。')
      : tx('共用一个数据集，第 1–1000 步用 768，第 1001–2000 步用 1024。'),
    keywords: '数据集排布 数据集阶段 dataset schedule',
    requires: 'data_stages',
    create() {
      const w = defaultWorkflow()
      node(w, 'dataset')!.params['data.resolution'] = 1024
      Object.assign(node(w, 'output')!.params, {
        'output.name': separate ? 'staged-datasets' : 'progressive-resolution',
        'training.save_every': 1000,
      })
      // The stage editor inserts the first stage before the existing dataset processor.
      const { change, fresh } = addDataStage(w, node(w, w.target)!, {
        end: 1000,
        total: 2000,
        resolution: separate ? 1024 : 768,
        newSource: separate,
      })
      const flow = { ...w, ...change, name: title }
      if (fresh) {
        fresh.label = tx('数据集 A')
        node(flow, 'subset')!.label = tx('数据集 B')
      }
      return flow
    },
  }
}

function previewTemplate() {
  const w = blank(tx('数据处理与预览'))
  w.nodes = [
    newBlock('caption', 0, 0, { 'data.caption_format': 'auto' }, 'caption'),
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
  w.name = tx('MOSS 损失与时间步')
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
  w.name = tx('新建 LoRA · 分层训练')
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
  w.name = tx('分组 LoRA · ATTN 与 FFN')
  const adapter = w.nodes.find((n) => n.kind === 'adapter')!
  adapter.kind = 'new_lora'
  adapter.params = { 'lora.rank': 16, 'lora.alpha': 32, 'lora.up_lr_ratio': 2 }
  for (const [key, title, rank, rate] of [
    ['attention', tx('注意力 · ATTN'), 16, 0.00003],
    ['ffn', tx('前馈 · FFN'), 8, 0.00002],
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
  w.name = tx('批次规划 · Token 预算')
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
  const w = blank(tx('实验对比 · Rank 与验证集'))
  w.target = 'train-a'
  w.nodes = [
    newBlock('model', 0, 0, { 'components.base_model': 'moss_image_base' }, 'model'),
    newBlock('subset', 0, 0, { 'data.caption_format': 'auto' }, 'subset'),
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
      link(task, output, 'output'),
      link('grad_monitor', task, 'grad_monitor'),
      link(task, 'comparison', 'metrics'),
    )
  }
  return { ...w, nodes: layout(w) }
}

// Both creation surfaces share this order. Filtering by engine capability must
// never interleave families or instantiate the unselected workflow graphs.
const sections = (): { group: string; items: Recipe[] }[] => [
  {
    group: 'MOSS-Image',
    items: [
      trainingTemplate('moss_image_base', '快速试训'),
      trainingTemplate('moss_image_base', '常规训练'),
      sliderTemplate('moss_image_base'),
      trainingTemplate('moss_image_sft', '快速试训'),
      trainingTemplate('moss_image_sft', '常规训练'),
      sliderTemplate('moss_image_sft'),
    ],
  },
  {
    group: 'Anima',
    items: [
      trainingTemplate('anima', '快速试训'),
      trainingTemplate('anima', '常规训练'),
      sliderTemplate('anima'),
    ],
  },
  {
    group: 'Krea 2',
    items: [
      trainingTemplate('krea2', '快速试训'),
      trainingTemplate('krea2', '常规训练'),
      sliderTemplate('krea2'),
    ],
  },
  {
    get group() {
      return tx('MOSS-Image Base 示例')
    },
    items: [
      {
        get title() {
          return tx('MOSS 单任务')
        },
        get summary() {
          return tx('从八个已连好的节点开始，适合首次训练 MOSS LoRA。已预填正负提示词，采样默认关闭。')
        },
        create: defaultWorkflow,
      },
      smallExample,
      {
        title: tx(sampleTitle),
        aliases: ['MOSS 16 GB · 1024'],
        summary: (optimizer) => tx('{0} · 1024 分辨率，训练 20 步，每 10 步及结束时采样出图。', optimizer),
        keywords: '图像 样图 预览',
        create: preset,
        requires: ['training_sinks', 'prompt_sizes'],
      },
      {
        get title() {
          return tx('MOSS 分件训练')
        },
        get summary() {
          return tx('分别指定 DiT、文本编码器、分词器和 VAE，适合模型分散在多个位置的情况。')
        },
        keywords: '分离 权重',
        create: componentTemplate,
        requires: 'modules',
      },
      {
        get title() {
          return tx('MOSS 损失与时间步')
        },
        get summary() {
          return tx('独立调节损失、时间步等训练策略，适合比较不同训练配置。')
        },
        create: strategyTemplate,
        requires: 'modules',
      },
      {
        title: tx(speedTitle),
        aliases: ['MOSS 16 GB · INT8 测速'],
        summary: (optimizer) =>
          tx('{0} · 1040 分辨率，固定 152 步，在同一数据集上比较 INT8 训练速度和占用。', optimizer),
        keywords: '速度 benchmark',
        create: () => preset('speed'),
      },
    ],
  },
  {
    get group() {
      return tx('数据与续训')
    },
    items: [
      {
        get title() {
          return tx('数据处理与预览')
        },
        get summary() {
          return tx('先看图片裁剪、增强、分桶和文本标签效果。此模板只预览数据。')
        },
        keywords: '数据集 图文对',
        create: previewTemplate,
        requires: 'preview',
        profiles: [],
      },
      stagedDataTemplate('resolution'),
      stagedDataTemplate('datasets'),
      {
        get title() {
          return tx('批次规划 · Token 预算')
        },
        get summary() {
          return tx('根据分辨率和 Token 预算安排每批图片数，并预览训练计划。')
        },
        create: budgetTemplate,
        requires: 'batch_planning',
      },
      {
        get title() {
          return tx('从已有保存点继续')
        },
        get summary() {
          return tx('接入完整保存点，保留优化器与训练进度。只持有权重时请用权重初始化。')
        },
        keywords: '续训 恢复 checkpoint resume',
        create: continueTemplate,
      },
    ],
  },
  {
    get group() {
      return tx('微调与对比')
    },
    items: [
      {
        get title() {
          return tx('新建 LoRA · 分层训练')
        },
        get summary() {
          return tx('设置秩、初始化方式和参与训练的层，控制微调范围。')
        },
        create: newLoRA,
        requires: 'lora_design',
      },
      {
        get title() {
          return tx('分组 LoRA · ATTN 与 FFN')
        },
        get summary() {
          return tx('分别设置注意力与前馈网络的秩和学习率。')
        },
        create: groupedLoRA,
        requires: 'layer_groups',
      },
      {
        get title() {
          return tx('LoRA 与 LoKr 对照')
        },
        get summary() {
          return tx('两个训练分支共用数据，分别提交 LoRA 与 LoKr 后比较。')
        },
        create: compareTemplate,
        requires: ['training_sinks', 'prompt_sizes'],
        profiles: ['moss_image_base/lora', 'moss_image_base/lokr'],
      },
      {
        get title() {
          return tx('实验对比 · Rank 与验证集')
        },
        get summary() {
          return tx('共用验证数据和底模，分两次训练比较不同秩下的表现。')
        },
        create: experimentTemplate,
        requires: 'experiments',
      },
    ],
  },
]
type Catalogs = Record<string, Partial<Catalog>>
const defaultPair = 'moss_image_base/lora'

// The connected service may have a different optimizer default from the offline catalog.
function describe(catalogs: Catalogs) {
  return sections().flatMap(({ group, items }) =>
    items.map((item) => {
      const pair = item.profiles?.[0] ?? defaultPair
      const key = 'training.optimizer'
      const summary =
        typeof item.summary === 'string'
          ? item.summary
          : item.summary(
              display(catalogs[pair]?.fields?.[key]?.default ?? offline.catalogs[pair].fields[key].default),
            )
      return { ...item, group, summary }
    }),
  )
}

export const templates = describe(offline.catalogs)

export function availableTemplates(features: string[], catalogs?: Catalogs) {
  return describe(catalogs ?? offline.catalogs).filter(
    (t) =>
      (!t.requires ||
        (Array.isArray(t.requires) ? t.requires : [t.requires]).every((key) => features.includes(key))) &&
      (!catalogs || (t.profiles ?? [defaultPair]).every((id) => Object.hasOwn(catalogs, id))),
  )
}
