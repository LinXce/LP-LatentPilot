import { tx } from '../i18n/core.ts'
import { dataSearchTerm } from './dataNames.ts'
import { searchKey, vramCapacity as capacity } from './nodeSearch.ts'
import type { MossVariant, Template } from './trainingTemplates.ts'

type Entry = Omit<Template, 'create'> & { group: string }
const oldLow = /(?<!极)低显存|(?<!ultra)low[\s_-]*vram/i
const lowRequest = (text: string) => oldLow.test(text) && !searchKey(text).includes('ultralowvram')
function exactTemplate<T extends Entry>(items: T[], query: string) {
  const key = searchKey(query)
  return (
    key &&
    items.find((t) => searchKey(t.title) === key || t.aliases?.some((name) => searchKey(name) === key))
  )
}

// Old search terms lead to the base recipe. Typing in a search field must
// never change the hardware settings of a workflow.
export function previousPlacement(items: Entry[], query: string) {
  const text = query.normalize('NFKC')
  if (!text || exactTemplate(items, text)) return
  const size = text.match(capacity)?.[1]
  if (size) return 'g' + size
  if (lowRequest(text)) return 'low'
}

export function templateHint(items: Entry[], query: string) {
  const setting = previousPlacement(items, query)
  if (!setting) return ''
  if (setting === 'low') return tx('创建后在「训练加速」开启「极低显存模式」。')
  return tx('创建后在「训练加速 → 显存档位」选择 {0} GB。', setting.slice(1))
}

export function filterTemplates<T extends Entry>(items: T[], query: string) {
  const exact = exactTemplate(items, query)
  if (exact) return [exact]
  const normalized = query.normalize('NFKC')
  if (capacity.test(normalized) || lowRequest(normalized)) {
    query = normalized.replace(capacity, ' ').replace(oldLow, ' ').trim()
    items = items.filter((t) => t.baseRecipe)
    if (/^moss(muon)?$/.test(searchKey(query))) return items.filter((t) => t.start?.variant === 'Base')
  }
  const compact = dataSearchTerm(searchKey(query))
  if (!compact) return items
  const words = query
    .trim()
    .split(/\s+/u)
    .map((s) => dataSearchTerm(searchKey(s)))
    .filter(Boolean)
  return items.filter((t) => {
    const text = [
      t.title,
      t.summary,
      t.keywords ?? '',
      ...(t.aliases ?? []).filter((name) => !capacity.test(name)),
    ]
      .map(searchKey)
      .join(' ')
    return searchKey(t.group) === compact || text.includes(compact) || words.every((w) => text.includes(w))
  })
}

export type TemplateChoice = Template & { group: string }

// Search the whole catalog before choosing a variant. An exact legacy name
// can reach SFT or an example even when Base is selected and examples are closed.
export function templateList(matches: TemplateChoice[], preferred: MossVariant, expanded: boolean) {
  const variants = [...new Set(matches.flatMap((t) => (t.start?.variant ? [t.start.variant] : [])))]
  const variant = variants.includes(preferred) ? preferred : variants[0]
  const main = matches.filter(
    (t) => !t.group || (t.start && (!t.start.variant || t.start.variant === variant)),
  )
  const examples = matches.filter((t) => t.group && !t.start)
  const collapsible = !!main.length && !!examples.length
  const show = expanded || !collapsible
  return {
    variants,
    variant,
    collapsible,
    expanded: show,
    count: examples.length,
    items: show ? [...main, ...examples] : main,
    sections: [main, show ? examples : []],
  }
}
