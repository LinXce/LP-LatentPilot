import { dataSearchTerm } from './dataNames.ts'
import { values } from './labels.ts'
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
  return !!text && ('显存档位'.includes(text) || text.match(vramCapacity)?.[0] === text)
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
  const hasTiers = snapshot.capabilities.features.includes('vram_budget')
  const fields = new Map<string, string>()
  for (const catalog of Object.values(snapshot.catalogs))
    for (const [key, field] of Object.entries(catalog.fields))
      if (!['output.directory', 'data.subsets', 'lora.groups'].includes(key)) fields.set(key, field.owner)
  const index = new Map<string, string>()
  for (const [kind, spec] of Object.entries(snapshot.capabilities.nodes)) {
    const terms = [kind, spec.title]
    if (kind === 'subset') terms.push('图文对', '图片目录')
    if (kind === 'dataset' || kind === 'buckets') terms.push('图像大小', '图片大小', '像素', 'megapixel')
    if (kind === 'layer_group' || kind === 'new_lora') terms.push('lora.groups')
    if (kind !== 'value') {
      for (const [key, owner] of fields) {
        if (acceptsField(kind, key, owner, spec)) {
          terms.push(key, parameterCaption(key))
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
    if (kind === 'runtime' && hasTiers && matchesVramTier(query)) return true
    if (terms.includes(dataSearchTerm(query))) return true
    if (kind !== 'model') return false
    const key = searchKey(text)
    return !!key && models.some((name) => name.includes(key))
  }
}
