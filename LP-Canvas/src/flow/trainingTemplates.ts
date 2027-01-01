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
  previousTitle?: string
  baseRecipe?: boolean
}

export const sampleTitle = 'MOSS · 训练中采样'
export const speedTitle = 'MOSS · INT8 测速'

// Keep the short demo, fixed benchmark and full epoch-based recipe independent.
// Only the benchmark preserves the two measured 672x1568 buckets at 1040.
function mossRecipe(mode: 'standard' | 'speed' | 'muon') {
  const muon = mode === 'muon'
  const speed = mode === 'speed'
  const accelerated = muon || speed
  const w = example()
  const options: Record<string, Params> = {
    model: { 'model.offline': true },
    subset: { 'data.caption_format': 'text' },
    dataset: {
      'data.resolution': speed ? 1040 : 1024,
      'data.buckets': true,
      'data.max_tokens': muon ? 4096 : 0,
    },
    adapter: {
      'lora.targets': 'all',
      'lora.rank': accelerated ? 32 : 16,
      'lora.alpha': accelerated ? 128 : 16,
    },
    output: muon
      ? {
          'output.name': 'moss-muon',
          'training.save_every': 0,
          'training.save_every_epochs': 4,
        }
      : { 'output.name': speed ? 'moss-int8-speed' : 'demo', 'training.save_every': speed ? 76 : 10 },
    train: {
      ...(muon ? { 'training.max_epochs': 50 } : { 'training.max_steps': speed ? 152 : 20 }),
      'training.seed': accelerated ? 0 : 42,
      'training.gradient_accumulation_steps': accelerated ? 1 : 2,
      'training.batch_size': 1,
    },
    optimizer: muon
      ? {
          'training.optimizer': 'muon',
          'training.learning_rate': 0.00005,
          'training.schedule': 'constant',
          'training.warmup_ratio': 0.05,
          'training.weight_decay': 0.01,
          'training.max_grad_norm': 1,
        }
      : {
          'training.optimizer': 'adamw',
          'training.learning_rate': speed ? 0.00005 : 0.0001,
          'training.schedule': 'cosine',
          'training.warmup_steps': speed ? 8 : 2,
          'training.min_lr_ratio': 0.1,
        },
    runtime: {
      'training.precision': 'bf16',
      'runtime.activation_offload': !accelerated,
      'runtime.auto_offload': true,
      'runtime.train_reserve_gib': 6,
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
      'runtime.offload_blocks': 36,
      'training.gradient_checkpointing': true,
    })
    if (muon) options.runtime['runtime.base_storage'] = 'int8'
  } else {
    options.sample = {
      'sample.prompts': ['an orange grid on a pale blue background'],
      'sample.negative_prompt': 'blurry, text, watermark, low quality',
      'sample.width': 768,
      'sample.height': 768,
      'sample.steps': 12,
      'sample.guidance': 3,
      'sample.every_steps': 10,
      'sample.at_end': true,
    }
  }
  for (const n of w.nodes) Object.assign(n.params, options[n.kind])
  for (const port of ['optimizer', 'runtime', 'sample']) {
    if (!options[port]) continue
    const node = newBlock(port, 0, 0, options[port], port)
    w.nodes.push(node)
    w.edges.push(link(port, 'train', port))
  }
  return w
}

export function preset(mode: 'standard' | 'speed' = 'standard') {
  const w = mossRecipe(mode)
  w.name = mode === 'speed' ? speedTitle : sampleTitle
  return { ...w, nodes: layout(w) }
}

function familyTemplate(base: 'anima' | 'krea2') {
  const w = example()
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
  return w
}

const families = {
  moss_image_base: { name: 'MOSS', rank: 32, alpha: 128, output: 'moss-muon' },
  moss_image_sft: { name: 'MOSS SFT', rank: 32, alpha: 128, output: 'moss-sft-muon' },
  anima: { name: 'Anima Base', rank: 32, alpha: 32 },
  krea2: { name: 'Krea 2 RAW', rank: 16, alpha: 16 },
}
type Base = keyof typeof families

// A template defines the training goal. Hardware placement is picked on the
// runtime node. The small example also changes image size and adapter rank.
export function trainingTemplate(base: Base): Template {
  const family = families[base]
  const moss = 'output' in family
  const precision = base === 'anima' ? 'BF16' : 'BF16 + INT8'
  const scope = moss ? '第 10–41 层，50 轮' : '注意力层，20 步'
  const note = moss
    ? '5% 预热后保持 0.00005，每 4 轮保存。'
    : base === 'anima'
      ? '可调节自注意力与交叉注意力。'
      : '自动卸载，预留 6 GiB。使用 RAW 或兼容的 INT8 权重。'
  const title = family.name + (moss ? ' · 50 轮' : ' · 分层 LoRA')
  return {
    title,
    baseRecipe: true,
    previousTitle: moss
      ? family.name + ' · Muon 50 轮'
      : base === 'krea2'
        ? 'Krea 2 RAW · 16 GB'
        : undefined,
    summary: `${moss ? 'Muon' : 'AdamW'} · 1024 · Rank ${family.rank} / Alpha ${family.alpha} · CUDA + ${precision}。${scope}。${note}`,
    keywords: 'LoRA 优化器 标准 ' + (base === 'moss_image_base' ? 'MOSS Base' : family.name),
    requires: moss ? 'warmup_ratio' : 'model_projections',
    profiles: [base + '/lora'],
    create: () => {
      const w = base === 'anima' || base === 'krea2' ? familyTemplate(base) : mossRecipe('muon')
      w.name = title
      node(w, 'model')!.params['components.base_model'] = base
      if (moss) node(w, 'output')!.params['output.name'] = family.output
      return { ...w, nodes: layout(w) }
    },
  }
}

export const smallExample: Template = {
  title: 'MOSS · 512 试训',
  previousTitle: 'MOSS · 极限样例',
  summary:
    'Muon · 512 · Rank 16 / Alpha 64 · CUDA + BF16 + INT8。第 10–41 层，50 轮。CPU 编码图像，逐层换入。尺寸和秩减半可能损失细节。',
  keywords: 'MOSS Base LoRA 小图 极限样例 显存优先 ultralowvram 极低显存 最低显存',
  profiles: ['moss_image_base/lora'],
  requires: ['warmup_ratio', 'low_vram', 'vae_encode_cpu'],
  create: () => {
    const w = mossRecipe('muon')
    w.name = smallExample.title
    node(w, 'output')!.params['output.name'] = 'moss-muon-ultra-vram'
    node(w, 'train')!.params['training.ema_device'] = 'cpu'
    const rt = node(w, 'runtime')!
    Object.assign(rt, updateMode(rt.params, rt.inactive, 'runtime.low_vram', true))
    rt.params['runtime.vae_encode_cpu'] = true
    node(w, 'dataset')!.params['data.resolution'] = 512
    Object.assign(node(w, 'adapter')!.params, { 'lora.rank': 16, 'lora.alpha': 64 })
    return { ...w, nodes: layout(w) }
  },
}
