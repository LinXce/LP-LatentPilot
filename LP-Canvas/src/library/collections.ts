import { modelKey } from '../flow/graph.ts'
import type { Params } from '../flow/types.ts'
import type { PresetKind } from './bindings.ts'
import type { Item } from './state.ts'

export type Entry = { name: string; params: Params }
export type Collection = { entries: Entry[]; primary: number; note: string }
export type Operation = 'add' | 'copy' | 'delete' | 'up' | 'down' | 'primary'

function titleFor(kind: PresetKind, i: number) {
  return (kind === 'model' ? '路径组 ' : '子集 ') + (i + 1)
}

export function representative(params: Params): string {
  const path =
    params['data.directory'] ||
    params['model.root'] ||
    params['model.transformer'] ||
    Object.entries(params).find(
      ([key, value]) => key.startsWith('model.') && (Array.isArray(value) ? value.length : value),
    )?.[1]
  return String(Array.isArray(path) ? (path[0] ?? '') : (path ?? ''))
}

export function collectionOf(kind: PresetKind, params: Params): Collection {
  return { primary: 0, note: '', entries: [{ name: titleFor(kind, 0), params }] }
}

export function cleaned(kind: PresetKind, input: Params) {
  const p = { ...input }
  if (kind === 'dataset') {
    if (p['data.caption_format'] !== 'fixed') delete p['data.fixed_caption']
    if (p['data.caption_format'] === 'layout_json') {
      delete p['data.prefix']
      delete p['data.suffix']
      delete p['data.flip']
    }
  }
  return p
}

export function validateCollection(kind: PresetKind, group: Collection): Collection {
  const names = new Set<string>()
  const entries = group.entries.map(({ name, params }, idx) => {
    const row = (kind === 'model' ? '路径组 ' : '子集 ') + (idx + 1)
    name = name.trim()
    if (!name) throw Error(row + ' 需要名称')
    const key = name.normalize('NFKC').toLowerCase()
    if (names.has(key)) throw Error(row + ' 的名称重复')
    names.add(key)
    if (Object.values(params).some((value) => typeof value === 'number' && !Number.isFinite(value)))
      throw Error(row + ' 含无效数字')
    return { name, params: cleaned(kind, params) }
  })
  return { ...group, note: group.note.trim(), entries }
}

export function modifyEntry(kind: PresetKind, group: Collection, index: number, change: Partial<Entry>) {
  const base = change.params?.[modelKey]
  const entries = group.entries.map((entry, i) => {
    if (i === index) return { ...entry, ...change }
    if (kind === 'model' && base && entry.params[modelKey] !== base)
      return { ...entry, params: { ...entry.params, [modelKey]: base } }
    return entry
  })
  return { ...group, entries }
}

export function changeOrder(kind: PresetKind, group: Collection, current: number, op: Operation) {
  const entries = group.entries.slice(),
    item = entries[current]
  if (!item) throw Error('请先选择有效条目')
  let active = item,
    preferred = entries[group.primary]
  if (op === 'add' || op === 'copy') {
    const used = new Set(entries.map((e) => e.name.trim().normalize('NFKC')))
    let i = entries.length
    while (used.has(titleFor(kind, i))) i++
    const params: Params =
      op === 'copy'
        ? { ...item.params }
        : kind === 'model'
          ? { [modelKey]: item.params[modelKey] ?? 'moss_image_base' }
          : {}
    if (kind === 'dataset') delete params['data.directory']
    active = { name: titleFor(kind, i), params }
    entries.push(active)
  } else if (op === 'primary') preferred = item
  else if (op === 'delete') {
    if (entries.length === 1) throw Error('请至少保留一项')
    entries.splice(current, 1)
    active = entries[Math.min(current, entries.length - 1)]
    if (preferred === item) preferred = active
  } else {
    const to = current + (op === 'up' ? -1 : 1)
    if (to < 0 || to >= entries.length) return { group, current }
    entries.splice(current, 1)
    entries.splice(to, 0, item)
  }
  return {
    group: { ...group, entries, primary: entries.indexOf(preferred) },
    current: entries.indexOf(active),
  }
}

export function selectedItem(row: Item, index: number): Item {
  if (!row.collection) return row
  const selected = row.collection.entries[index]
  if (!selected) throw Error('所选路径已变更，请刷新')
  return {
    ...row,
    payload: selected.params,
    issues: row.issues.filter((issue) => issue.index === undefined || issue.index === index),
  }
}
