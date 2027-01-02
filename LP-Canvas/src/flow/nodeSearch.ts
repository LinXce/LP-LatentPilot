import { dataSearchTerm } from './dataNames.ts'
import { rawLabel, values } from './labels.ts'
import { tx } from '../i18n/core.ts'
import { parameterCaption } from './parameterInfo.ts'
import type { Snapshot } from './types.ts'
import { acceptsField } from './valueLinks.ts'

// Tolerate spacing and full-width input in model names without changing the
// punctuation of native fields such as "lora.rank".
export function searchKey(text: string) {
  return text
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[\s·._-]+/g, '')
}

// The library, parameter search and old template aliases accept the same spellings.
export const vramCapacity = /(?<!\d)(24|16|8|4)\s*g(?:i?b)?(?![a-z\d])/i
export function matchesVramTier(query: string) {
  const text = query.normalize('NFKC').trim()
  return (
    !!text &&
    ('显存档位'.includes(text) ||
      (text.length >= 3 && 'vram tier'.includes(text.toLowerCase())) ||
      text.match(vramCapacity)?.[0] === text)
  )
}

// INT8 is a Muon storage setting. Keep the optimizer identifier unchanged.
export function matchesMuonMomentum(text: string) {
  return ['muon8bit', 'muonint8', '8bit', 'int8'].includes(searchKey(text))
}

export function matchesOptimizer(text: string, choices: readonly unknown[]) {
  const name = searchKey(text)
  const key = name === 'adaw8bit' ? 'adamw8bit' : name
  return !!key && choices.some((choice) => String(choice).includes(key))
}

function modelNames(snapshot: Snapshot) {
  const { compatibility, base_models } = snapshot.capabilities.components
  const names = new Set<string>()
  for (const id of new Set(compatibility.map((pair) => pair.base_model))) {
    const model = base_models?.find((entry) => entry.id === id)
    names.add(id)
    if (model?.label) names.add(model.label)
    if (model?.architecture) names.add(model.architecture)
    if (Object.hasOwn(values, id)) names.add(values[id])
    // Keep short family names such as "MOSS SFT" for older engine catalogs.
    const parts = id.split('_')
    if (parts.length > 2) names.add(parts[0] + ' ' + parts.at(-1))
  }
  return [...names].map(searchKey)
}

// Rebuild on catalog changes only. An editable field can live on several nodes.
export function nodeSearch(snapshot: Snapshot) {
  const models = modelNames(snapshot)
  const optimizers = [
    ...new Set(
      Object.values(snapshot.catalogs).flatMap((c) => c.fields['training.optimizer']?.choices ?? []),
    ),
  ]
  const hasTiers = snapshot.capabilities.features.includes('vram_budget')
  const fields = new Map<string, string>()
  for (const catalog of Object.values(snapshot.catalogs))
    for (const [key, field] of Object.entries(catalog.fields))
      if (!['output.directory', 'data.subsets', 'data.stages', 'lora.groups'].includes(key))
        fields.set(key, field.owner)
  const index = new Map<string, string>()
  for (const [kind, spec] of Object.entries(snapshot.capabilities.nodes)) {
    const terms = [kind, spec.title, tx(spec.title)]
    if (kind === 'runtime')
      terms.push(
        '运行资源',
        '加速策略',
        '算子',
        '自动调优',
        '本机测速',
        'auto tune',
        'benchmark',
        'offload',
        'gradient checkpointing',
        'acceleration',
        'kernel',
      )
    if (kind === 'adapter') terms.push('LoRA', 'DoRA', 'LoRA+', 'LoKr', 'LoHa', 'BOFT')
    if (kind === 'lora_kernel') terms.push('LoRA 前向与反向', 'LoKr 算子', '微调算子')
    if (kind === 'int8_kernel') terms.push('INT8 矩阵融合', '量化算子', '低精度算子')
    if (kind === 'ffn_kernel') terms.push('前馈分块与缓存')
    if (kind === 'muon_kernel') terms.push('Muon 更新', 'AdamW 算子')
    if (kind === 'norm_kernel') terms.push('RMSNorm', 'RoPE', '归一化与旋转')
    if (kind === 'subset') terms.push('图文对', '图片目录', 'image folder', 'captions')
    if (kind === 'slider')
      terms.push(
        '概念滑块',
        '滑杆',
        '双向',
        '配对图片',
        '文本方向',
        'concept sliders',
        'sliderlora',
        'paired images',
        'text direction',
      )
    if (kind === 'dataset' || kind === 'buckets')
      terms.push(
        '图像大小',
        '图片大小',
        '像素',
        'megapixel',
        'resolution',
        'image size',
        '多档',
        '多分辨率',
        'multi-resolution',
        '分桶步长',
        'bucket step',
      )
    if (kind === 'layer_group' || kind === 'new_lora') terms.push('lora.groups')
    if (kind !== 'value') {
      for (const [key, owner] of fields) {
        if (acceptsField(kind, key, owner, spec)) {
          terms.push(key, rawLabel(key), parameterCaption(key))
        }
      }
    }
    index.set(kind, terms.join(' ').toLowerCase())
  }
  return (kind: string, text: string) => {
    const terms = index.get(kind)
    if (terms === undefined) return false
    const query = text.trim().toLowerCase()
    if (['数据子集', '子集'].includes(query)) return kind === 'subset'
    if (query === '字幕处理') return kind === 'caption'
    if (query === 'mp') return kind === 'dataset' || kind === 'buckets'
    if (kind === 'optimizer' && matchesOptimizer(query, optimizers)) return true
    if (terms.includes('training.muon_momentum_precision') && matchesMuonMomentum(query)) return true
    if (kind === 'runtime' && hasTiers && matchesVramTier(query)) return true
    if (terms.includes(dataSearchTerm(query))) return true
    if (kind !== 'model') return false
    const key = searchKey(text)
    return !!key && models.some((name) => name.includes(key))
  }
}
