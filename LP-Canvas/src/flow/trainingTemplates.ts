import { tx } from '../i18n/core.ts'
import { updateMode } from './conditional.ts'
import { example, link, newBlock, node } from './graph.ts'
import { layout } from './visual.ts'
import type { Params, Workflow } from './types.ts'

export type Template = {
  title: string
  summary: string
  create: () => Workflow
  requires?: string | string[]
  profiles?: string[]
  keywords?: string
  aliases?: string[]
  start?: { purpose: Purpose; detail: string; variant?: MossVariant }
  // Historical memory-tier names resolve to the same training recipe as before.
  baseRecipe?: boolean
}

export type Recipe = Omit<Template, 'summary'> & {
  summary: string | ((optimizer: string) => string)
}

export const sampleTitle = 'MOSS · 训练中采样'
export const speedTitle = 'MOSS · INT8 测速'

const trialSteps = 20
const mossPlan = { epochs: 50, interval: 4, warmup: 0.05 }
const attentionPlan = { epochs: 10, interval: 2 }

// Only template factories opt into this branch. Restoring a saved graph never adds nodes.
function withSampler(
  source: Workflow,
  sample: Params = { 'sample.enabled': false },
  prompts: Params = {
    'sample.prompts': [
      {
        prompt: 'a red fox sitting in a pine forest, soft morning light, detailed fur, natural colors',
        width: 768,
        height: 768,
      },
    ],
    'sample.negative_prompt':
      'blurry, low quality, distorted anatomy, extra limbs, text, watermark, signature',
  },
) {
  const w = {
    ...source,
    nodes: [
      ...source.nodes,
      newBlock('sample', 0, 0, sample, 'sample'),
      newBlock('prompts', 0, 0, prompts, 'prompts'),
    ],
    edges: [...source.edges, link(source.target, 'sample', 'sample'), link('prompts', 'sample', 'prompts')],
  }
  return { ...w, nodes: layout(w) }
}

export function defaultWorkflow() {
  return withSampler(example())
}

// Trial and epoch runs differ only in duration, save interval, and warmup unit.
// The sampling demo and benchmark keep their own hardware settings.
function mossRecipe(mode: 'standard' | 'speed' | 'regular' | 'trial') {
  const starter = mode === 'regular' || mode === 'trial'
  const speed = mode === 'speed'
  const accelerated = starter || speed
  const w = example()
  const options: Record<string, Params> = {
    model: { 'model.offline': true },
    subset: { 'data.caption_format': 'text' },
    dataset: {
      'data.resolution': speed ? 1040 : 1024,
      'data.buckets': true,
      'data.max_tokens': starter ? 4096 : 0,
    },
    adapter: {
      'lora.targets': 'all',
      'lora.rank': accelerated ? 32 : 16,
      'lora.alpha': accelerated ? 128 : 16,
    },
    output:
      mode === 'regular'
        ? {
            'output.name': 'moss-muon',
            'training.save_every': 0,
            'training.save_every_epochs': mossPlan.interval,
          }
        : { 'output.name': speed ? 'moss-int8-speed' : 'demo', 'training.save_every': speed ? 76 : 10 },
    train: {
      ...(mode === 'regular'
        ? { 'training.max_epochs': mossPlan.epochs }
        : { 'training.max_steps': speed ? 152 : trialSteps }),
      'training.seed': accelerated ? 0 : 42,
      'training.gradient_accumulation_steps': accelerated ? 1 : 2,
      'training.batch_size': 1,
    },
    optimizer: starter
      ? {
          'training.learning_rate': 0.00005,
          'training.schedule': 'constant',
          // Trial runs also work with older engines without warmup_ratio.
          ...(mode === 'trial'
            ? { 'training.warmup_steps': Math.round(trialSteps * mossPlan.warmup) }
            : { 'training.warmup_ratio': mossPlan.warmup }),
          'training.weight_decay': 0.01,
          'training.max_grad_norm': 1,
        }
      : {
          'training.learning_rate': speed ? 0.00005 : 0.0001,
          'training.schedule': 'cosine',
          'training.warmup_steps': speed ? 8 : 2,
          'training.min_lr_ratio': 0.1,
        },
    runtime: {
      'training.precision': 'bf16',
      // Let the engine choose the reserve floor and activation offload for starters.
      ...(!starter && { 'runtime.activation_offload': !accelerated, 'runtime.train_reserve_gib': 6 }),
      'runtime.auto_offload': true,
      'runtime.vae_tiling': true,
      'runtime.ram_cache_mib': 256,
    },
  }
  if (accelerated) {
    options.adapter['lora.blocks'] = Array.from({ length: 32 }, (_, i) => i + 10)
    Object.assign(options.train, {
      'training.ema_window': 0.1,
      'training.ema_device': 'device',
    })
    Object.assign(options.runtime, {
      'runtime.device': 'cuda',
      'runtime.compute_mode': 'fast_int8',
      // Only the explicit benchmark pins the reference machine's placement.
      ...(speed && { 'runtime.offload_blocks': 36 }),
    })
    if (starter) options.runtime['runtime.base_storage'] = 'int8'
  }
  for (const n of w.nodes) Object.assign(n.params, options[n.kind])
  for (const port of ['optimizer', 'runtime']) {
    if (!options[port]) continue
    const node = newBlock(port, 0, 0, options[port], port)
    w.nodes.push(node)
    w.edges.push(link(port, 'train', port))
  }
  return w
}

export function preset(mode: 'standard' | 'speed' = 'standard') {
  const w = mossRecipe(mode)
  w.name = tx(mode === 'speed' ? speedTitle : sampleTitle)
  if (mode === 'speed') return { ...w, nodes: layout(w) }
  return withSampler(
    w,
    {
      'sample.steps': 12,
      'sample.guidance': 3,
      'sample.every_steps': 10,
      'sample.at_end': true,
    },
    {
      'sample.prompts': [{ prompt: 'an orange grid on a pale blue background', width: 768, height: 768 }],
      'sample.negative_prompt': 'blurry, text, watermark, low quality',
    },
  )
}

function familyTemplate(base: 'anima' | 'krea2', trial: boolean) {
  const w = example()
  const options: Record<string, Params> = {
    model: { 'components.base_model': base, 'model.offline': true },
    dataset: { 'data.resolution': 1024 },
    train: trial ? { 'training.max_steps': trialSteps } : { 'training.max_epochs': attentionPlan.epochs },
    output: trial
      ? { 'output.name': base + '-study', 'training.save_every': 10 }
      : {
          'output.name': base + '-lora',
          'training.save_every': 0,
          'training.save_every_epochs': attentionPlan.interval,
        },
  }
  for (const n of w.nodes) {
    if (n.kind === 'adapter') {
      n.kind = 'new_lora'
      n.params = {}
    } else if (options[n.kind]) Object.assign(n.params, options[n.kind])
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
  return w
}

const families = {
  moss_image_base: {
    name: 'MOSS-Image Base',
    variant: 'Base',
    output: 'moss-muon',
    trial: 'moss-base-trial',
  },
  moss_image_sft: {
    name: 'MOSS-Image SFT',
    variant: 'SFT',
    output: 'moss-sft-muon',
    trial: 'moss-sft-trial',
  },
  anima: { name: 'Anima Base', rank: 32 },
  krea2: { name: 'Krea 2 RAW', rank: 16 },
} as const
type Base = keyof typeof families
export function hasRecipe(base: string): base is Base {
  return Object.hasOwn(families, base)
}
export type MossVariant = 'Base' | 'SFT'
type Purpose = '快速试训' | '常规训练' | 'Slider LoRA'

export function sliderTemplate(base: Base): Recipe {
  const family = families[base]
  const title = family.name + ' · Slider LoRA'
  return {
    title,
    profiles: [base + '/lora'],
    requires: 'slider_lora',
    keywords: '概念滑块 滑杆 双向 方向 配对图片 图像对 纯文本 sliderlora concept sliders ' + base,
    start: {
      purpose: 'Slider LoRA',
      detail: tx('配对图片或文本方向'),
      variant: 'variant' in family ? family.variant : undefined,
    },
    summary: (optimizer) =>
      tx(
        '先选两个图片目录，或切到文本方向填写三条提示词。{0}，100 步，Rank 8 / Alpha 8。导出同一份 LoRA，用正负权重调节方向。',
        optimizer,
      ),
    create: () => {
      const w = example()
      w.name = title
      node(w, 'model')!.params = { 'components.base_model': base, 'model.offline': true }
      node(w, 'adapter')!.params = { 'components.adapter': 'lora', 'lora.rank': 8, 'lora.alpha': 8 }
      const source = newBlock('slider', 0, 0, {}, 'slider')
      w.nodes = w.nodes.map((n) => (n.kind === 'subset' ? source : n))
      w.edges = w.edges.map((e) => (e.source === 'subset' ? { ...e, source: source.id } : e))
      node(w, 'dataset')!.params = { 'data.resolution': 1024 }
      node(w, 'train')!.params = { 'training.max_steps': 100, 'training.batch_size': 1 }
      node(w, 'output')!.params = {
        'output.name': base.replaceAll('_', '-') + '-slider',
        'training.save_every': 50,
        'output.export_ema': false,
      }
      for (const part of ['runtime', 'optimizer']) {
        w.nodes.push(newBlock(part, 0, 0, {}, part))
        w.edges.push(link(part, 'train', part))
      }
      return withSampler(w)
    },
  }
}

// Keep historical recipes available by their exact names, including the
// original 20-step attention runs and both 50-epoch MOSS workflows.
export function trainingTemplate(
  base: Base,
  purpose: Exclude<Purpose, 'Slider LoRA'> = base.startsWith('moss_') ? '常规训练' : '快速试训',
): Recipe {
  const family = families[base]
  const moss = 'variant' in family
  const trial = purpose === '快速试训'
  const title = family.name + ' · ' + tx(purpose)
  const { epochs, interval } = moss ? mossPlan : attentionPlan
  const detail = trial
    ? tx('{0} 步，检查训练与保存', trialSteps)
    : tx('{0} 轮，每 {1} 轮保存', epochs, interval)
  const plan = tx('按完整数据集训练 {0} 轮，每 {1} 轮保存。', epochs, interval)
  const common = {
    title,
    start: { purpose, detail, variant: moss ? family.variant : undefined },
    profiles: [base + '/lora'],
    keywords: [
      base,
      moss ? 'MOSS ' + family.variant : family.name,
      'LoRA',
      trial ? '入门 试跑 测试' : '按轮 正式 标准',
    ].join(' '),
  }
  if (base === 'moss_image_base' || base === 'moss_image_sft') {
    const old = base === 'moss_image_base' ? 'MOSS' : 'MOSS SFT'
    return {
      ...common,
      baseRecipe: !trial,
      aliases: trial ? [] : [old + ' · 50 轮', old + ' · Muon 50 轮'],
      requires: trial ? undefined : 'warmup_ratio',
      summary: (optimizer) =>
        trial
          ? tx(
              '沿用常规训练的 {0}、1024 分辨率、Rank 32 / Alpha 128 和第 10–41 层，INT8 加速试训 {1} 步。',
              optimizer,
              trialSteps,
            )
          : tx(
              '{0}{1} · 1024 · Rank 32 / Alpha 128 · 第 10–41 层。CUDA + BF16 + INT8，5% 预热后保持 0.00005。',
              plan,
              optimizer,
            ),
      create: () => {
        const w = mossRecipe(trial ? 'trial' : 'regular')
        node(w, 'model')!.params['components.base_model'] = base
        node(w, 'output')!.params['output.name'] = trial ? families[base].trial : families[base].output
        w.name = title
        return withSampler(w)
      },
    }
  }
  const { rank } = families[base]
  const precision =
    base === 'anima' ? tx('BF16，先核对两套分词器。') : tx('BF16 + INT8，使用 RAW 或兼容的 INT8 权重。')
  return {
    ...common,
    baseRecipe: trial,
    aliases: trial
      ? [family.name + ' · 分层 LoRA', ...(base === 'krea2' ? ['Krea 2 RAW · 16 GB'] : [])]
      : [],
    requires: 'model_projections',
    summary: (optimizer) =>
      tx(
        '{0}注意力层 LoRA · {1} · 1024 · Rank {2} / Alpha {3}。CUDA + {4}',
        trial ? tx('先跑 {0} 步检查模型、数据和权重输出。', trialSteps) : plan,
        optimizer,
        rank,
        rank,
        precision,
      ),
    create: () => {
      const w = familyTemplate(base, trial)
      w.name = title
      return withSampler(w)
    },
  }
}

export const smallExample: Recipe = {
  get title() {
    return tx('MOSS · 512 试训')
  },
  aliases: ['MOSS · 极限样例'],
  summary: (optimizer) =>
    tx(
      '{0} · 512 · Rank 16 / Alpha 64 · CUDA + BF16 + INT8。第 10–41 层，50 轮。CPU 编码图像，逐层换入。尺寸和秩减半可能损失细节。',
      optimizer,
    ),
  keywords: 'MOSS Base LoRA 小图 极限样例 显存优先 ultralowvram 极低显存 最低显存',
  profiles: ['moss_image_base/lora'],
  requires: ['warmup_ratio', 'low_vram', 'vae_encode_cpu'],
  create: () => {
    const w = mossRecipe('regular')
    w.name = smallExample.title
    node(w, 'output')!.params['output.name'] = 'moss-muon-ultra-vram'
    node(w, 'train')!.params['training.ema_device'] = 'cpu'
    const rt = node(w, 'runtime')!
    // Preserve the 512 example's original settings when leaving low VRAM mode.
    Object.assign(rt.params, {
      'runtime.activation_offload': false,
      'runtime.train_reserve_gib': 6,
      'runtime.offload_blocks': 36,
    })
    Object.assign(rt, updateMode(rt.params, rt.inactive, 'runtime.low_vram', true))
    rt.params['runtime.vae_encode_cpu'] = true
    node(w, 'dataset')!.params['data.resolution'] = 512
    Object.assign(node(w, 'adapter')!.params, { 'lora.rank': 16, 'lora.alpha': 64 })
    return { ...w, nodes: layout(w) }
  },
}
