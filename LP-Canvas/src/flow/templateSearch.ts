import { dataSearchTerm } from './dataNames.ts'
import { searchKey, vramCapacity as capacity } from './nodeSearch.ts'
import type { Template } from './trainingTemplates.ts'

type Entry = Omit<Template, 'create'> & { group: string }
const oldLow = /(?<!极)低显存|(?<!ultra)low[\s_-]*vram/i
const lowRequest = (text: string) => oldLow.test(text) && !searchKey(text).includes('ultralowvram')
function exactTemplate<T extends Entry>(items: T[], query: string) {
  const key = searchKey(query)
  return (
    key &&
    items.find((t) => searchKey(t.title) === key || (t.previousTitle && searchKey(t.previousTitle) === key))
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
  if (setting === 'low') return '创建后在「运行资源」开启「显存优先」。'
  return '创建后在「运行资源 → 显存档位」选择 ' + setting.slice(1) + ' GB。'
}

export function filterTemplates<T extends Entry>(items: T[], query: string) {
  const exact = exactTemplate(items, query)
  if (exact) return [exact]
  const normalized = query.normalize('NFKC')
  if (capacity.test(normalized) || lowRequest(normalized)) {
    query = normalized.replace(capacity, ' ').replace(oldLow, ' ').trim()
    items = items.filter((t) => t.baseRecipe)
    if (/^moss(muon)?$/.test(searchKey(query))) return items.filter((t) => t.group === 'MOSS')
  }
  const compact = dataSearchTerm(searchKey(query))
  if (!compact) return items
  const words = query
    .trim()
    .split(/\s+/u)
    .map((s) => dataSearchTerm(searchKey(s)))
    .filter(Boolean)
  return items.filter((t) => {
    const text = [t.title, t.summary, t.keywords ?? ''].map(searchKey).join(' ')
    return searchKey(t.group) === compact || text.includes(compact) || words.every((w) => text.includes(w))
  })
}
