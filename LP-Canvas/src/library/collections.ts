import { tx } from '../i18n/core.ts'
import { captionAllowed, captionDependents } from '../flow/captions.ts'
import { label } from '../flow/labels.ts'
import { modelKey, offline } from '../flow/catalog.ts'
import type { Params } from '../flow/types.ts'
import type { PresetKind } from './bindings.ts'
import { datasetResource, newDataset } from './subsets.ts'
import { detachImages } from '../flow/datasetEdits.ts'
import type { Item } from './state.ts'

export type Entry = { name: string; params: Params }
export type Collection = {
  entries: Entry[]
  primary: number
  note: string
  paired?: boolean
  caption?: string
}
export type Operation = 'add' | 'copy' | 'delete' | 'up' | 'down' | 'primary'

function titleFor(kind: PresetKind, i: number) {
  return (kind === 'model' ? tx('路径组 ') : tx('数据集 ')) + (i + 1)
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
    for (const key of captionDependents) if (!captionAllowed(key, p)) delete p[key]
  }
  return p
}

export class CollectionError extends Error {
  index: number
  field: string
  constructor(message: string, index: number, field: string) {
    super(message)
    this.index = index
    this.field = field
  }
}

export function validateCollection(
  kind: PresetKind,
  group: Collection,
  fields = Object.values(offline.catalogs)[0].fields,
): Collection {
  const names = new Set<string>()
  const entries = group.entries.map(({ name, params }, idx) => {
    const row = titleFor(kind, idx)
    name = name.trim()
    const problem = (message: string, field: string) => new CollectionError(row + ' ' + message, idx, field)
    if (!name) throw problem(tx('需要名称'), 'name')
    const key = name.normalize('NFKC').toLowerCase()
    if (names.has(key)) throw problem(tx('的名称重复'), 'name')
    names.add(key)
    for (const [key, n] of Object.entries(params)) {
      if (typeof n !== 'number') continue
      const f = fields[key]
      if (!Number.isFinite(n)) throw problem(tx('{0} 含无效数字', label(key)), key)
      if (
        f &&
        ((f.minimum !== null && n < f.minimum) ||
          (f.maximum !== null && n > f.maximum) ||
          (f.type === 'int' && !Number.isInteger(n)))
      ) {
        throw problem(
          tx(
            '{0} 应为 {1} 到 {2} 之间的{3}',
            label(key),
            f.minimum,
            f.maximum,
            f.type === 'int' ? tx('整数') : tx('数值'),
          ),
          key,
        )
      }
    }
    if (kind === 'dataset') {
      if (!params['data.directory']) throw problem(tx('请选择数据目录'), 'data.directory')
      if (params['data.caption_format'] === 'fixed' && !String(params['data.fixed_caption'] ?? '').trim())
        throw problem(tx('请填写固定提示词'), 'data.fixed_caption')
    } else if (!representative(params)) throw problem(tx('请选择管线目录或模型分件'), 'model.root')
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
  if (!item) throw Error(tx('请先选择有效条目'))
  let active = item,
    preferred = entries[group.primary]
  if (op === 'add' || op === 'copy') {
    const used = new Set(entries.map((e) => e.name.trim().normalize('NFKC')))
    let i = entries.length
    while (used.has(titleFor(kind, i))) i++
    const params: Params =
      op === 'copy'
        ? kind === 'dataset'
          ? datasetResource(item.params)
          : { ...item.params }
        : kind === 'model'
          ? { [modelKey]: item.params[modelKey] ?? 'moss_image_base' }
          : newDataset()
    if (kind === 'dataset') {
      delete params['data.directory']
      detachImages(params)
    }
    active = { name: titleFor(kind, i), params }
    entries.push(active)
  } else if (op === 'primary') preferred = item
  else if (op === 'delete') {
    if (entries.length === 1) throw Error(tx('请至少保留一项'))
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
  if (!selected) throw Error(tx('所选路径已变更，请刷新'))
  return {
    ...row,
    payload: selected.params,
    issues: row.issues.filter((issue) => issue.index === undefined || issue.index === index),
  }
}
