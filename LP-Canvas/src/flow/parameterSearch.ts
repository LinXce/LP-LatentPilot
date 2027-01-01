import { tx } from '../i18n/core.ts'
import { adapterKey } from './catalog'
import { doraKey } from './adapterMode'
import { unitSearch } from './parameterUnits'
import { budgetKey } from './vramPresets'
import { label, rawLabel } from './labels'
import type { ParameterRow } from './parameterRows'
import { matchesMuonMomentum, matchesOptimizer, matchesVramTier } from './nodeSearch'
import { dataSearchTerm } from './dataNames'

// Keep both halves of a compound control reachable when filtering. A custom
// projection cannot be enabled without its target selector and vice versa.
function filterRows(rows: ParameterRow[], test: (row: ParameterRow) => boolean) {
  const matches = rows.filter(test)
  if (matches.length === rows.length) return rows
  if (!matches.length) return matches
  const found = new Set(matches)
  const interval = rows.some((row) => (row.interval || row.secondInterval) && found.has(row))
  for (const [i, row] of rows.entries()) {
    if (!row.followsTarget) continue
    const parent = rows[i - 1]
    if (parent && (found.has(parent) || found.has(row))) {
      found.add(parent)
      found.add(row)
    }
  }
  return rows.filter((row) => (interval && (row.interval || row.secondInterval)) || found.has(row))
}
// The graph has already recomputed dependencies by this point. Only reuse
// the visible page's immutable descriptors when every attribute still matches.
function sameRow(a: ParameterRow, b: ParameterRow) {
  if (a === b) return true
  const keys = Object.keys(a) as (keyof ParameterRow)[]
  if (keys.length !== Object.keys(b).length) return false
  for (const key of keys) if (a[key] !== b[key]) return false
  return true
}
export function stableFields(next: ParameterRow[], previous?: ParameterRow[]) {
  if (!previous || next === previous || next.length !== previous.length) return next
  return next.every((row, i) => sameRow(row, previous[i])) ? previous : next
}

export function modifiedRows(rows: ParameterRow[]) {
  return filterRows(rows, (row) => row.modified)
}

function matchesRow({ key, f, interval }: ParameterRow, search: string) {
  return (
    (interval &&
      [
        interval.title,
        label(interval.steps),
        label(interval.epochs),
        interval.steps,
        interval.epochs,
        tx('步数 轮次 同时'),
      ]
        .join(' ')
        .toLowerCase()
        .includes(search)) ||
    (key === 'training.optimizer' && matchesOptimizer(search, f.choices)) ||
    ((key === adapterKey || key === doraKey) &&
      [doraKey, 'LoRA+', ...f.choices].some((v) => String(v).toLowerCase().includes(search))) ||
    (key === 'training.muon_momentum_precision' && matchesMuonMomentum(search)) ||
    (key === budgetKey && matchesVramTier(search)) ||
    (key === 'data.validation_only' &&
      tx('数据集用途 参与训练 仅用于验证').toLowerCase().includes(search)) ||
    (key === 'data.validation_split' &&
      tx('验证集来源 验证集比例 按比例 独立目录').toLowerCase().includes(search)) ||
    unitSearch(key, search) ||
    [key, rawLabel(key), f.editorLabel ?? label(key), f.detail, tx(f.detail)]
      .join(' ')
      .toLowerCase()
      .includes(search)
  )
}

export function matchingRows(rows: ParameterRow[], query: string) {
  const search = dataSearchTerm(query.toLowerCase().trim())
  return search ? filterRows(rows, (row) => matchesRow(row, search)) : rows
}

// A broad search like "training." can match hundreds of controls on a single
// page. Never break a node across pages, or repaginate normal editing when
// an optional section expands. The directory and count still cover all hits.
export function parameterPages<T extends { visible: readonly unknown[] }>(
  entries: T[],
  searching: boolean,
) {
  const pages: T[][] = [[]]
  let current = pages[0],
    fields = 0
  for (const entry of entries) {
    if (current.length === 18 || (searching && current.length && fields + entry.visible.length > 128)) {
      current = []
      pages.push(current)
      fields = 0
    }
    current.push(entry)
    fields += entry.visible.length
  }
  return pages
}

// Many branches use the same catalog fields. Cache only for one pass, with
// no cross-query state to invalidate on language or model changes. Interval
// rows can show different controls even when they share a field descriptor.
export function parameterSearch(query: string) {
  const search = dataSearchTerm(query.toLowerCase().trim())
  const seen = new Map<ParameterRow['f'], { key: string; match: boolean }>()
  function matches(row: ParameterRow) {
    if (row.interval) return matchesRow(row, search)
    const prior = seen.get(row.f)
    if (prior?.key === row.key) return prior.match
    const match = matchesRow(row, search)
    seen.set(row.f, { key: row.key, match })
    return match
  }
  return (rows: ParameterRow[]) => (search ? filterRows(rows, matches) : rows)
}
