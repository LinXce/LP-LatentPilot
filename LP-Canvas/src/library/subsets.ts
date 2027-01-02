import { tx } from '../i18n/core.ts'
import { branchIndex } from '../flow/branches.ts'
import { newBlock, link, node, offline } from '../flow/graph.ts'
import { effective } from '../flow/modules.ts'
import { exceedsCapacity } from '../flow/workflowSize.ts'
import type { Block, Params, Workflow } from '../flow/types.ts'
import type { Entry } from './collections.ts'
import { place } from './placement.ts'

const defaults = Object.values(offline.catalogs)[0].fields
export const subsetKeys = Object.keys(defaults).filter((k) => defaults[k].owner === 'subset')
// Older entries can include workflow settings. Keep those only when
// initializing nodes, never when replacing a resource in a configured node.
export const datasetResourceKeys = [
  'data.directory',
  'data.mask_directory',
  'data.recursive',
  'data.caption_format',
  'data.caption_extension',
  'data.fixed_caption',
  'data.prefix',
  'data.suffix',
  'data.edits',
]
// Gallery indexing needs pairing rules only. Keep training settings, the
// fixed prompt and any other values on the canvas.
export function galleryPayload(params: Params) {
  return Object.fromEntries(
    ['data.directory', 'data.recursive', 'data.caption_format', 'data.caption_extension']
      .filter((key) => key in params)
      .map((key) => [key, params[key]]),
  )
}
export const newDataset = (): Params => ({ 'data.recursive': true, 'data.caption_format': 'auto' })
export function datasetResource(params: Params): Params {
  return Object.fromEntries(Object.entries(params).filter(([key]) => datasetResourceKeys.includes(key)))
}
export function legacyOptions(params: Params) {
  return subsetKeys.filter(
    (key) => !datasetResourceKeys.includes(key) && key in params && params[key] !== defaults[key].default,
  )
}
export type DirectoryKey = (ref: string) => string
function directoryCheck(toKey: DirectoryKey) {
  const seen = new Map<string, boolean>()
  return (params: Params, existing = false) => {
    const ref = params['data.directory']
    if (typeof ref !== 'string' || !ref) {
      if (existing) return
      throw Error(tx('数据目录已丢失'))
    }
    const path = toKey(ref)
    const recursive = Boolean(params['data.recursive'] ?? defaults['data.recursive'].default)
    if (!existing) {
      if (seen.has(path)) throw Error(tx('「数据集处理」已接入相同目录，请选择其他数据集或目录'))
      for (const [other, nested] of seen) {
        if ((nested && path.startsWith(other + '/')) || (recursive && other.startsWith(path + '/')))
          throw Error(tx('目录与另一个递归读取的目录重叠，请检查父目录的递归读取设置'))
      }
    }
    seen.set(path, recursive)
  }
}

export function siblings(w: Workflow, dataset: string) {
  const { byId, incoming } = branchIndex(w)
  return (incoming.get(dataset) ?? []).filter((e) => e.port === 'subset').map((e) => byId.get(e.source))
}

export function distinct(w: Workflow, host: Block, params: Params, toKey: DirectoryKey) {
  const { outgoing } = branchIndex(w)
  const sets =
    host.kind === 'dataset'
      ? [host.id]
      : (outgoing.get(host.id) ?? []).filter((e) => e.port === 'subset').map((e) => e.target)
  for (const dst of sets) {
    const add = directoryCheck(toKey)
    for (const other of siblings(w, dst)) if (other && other.id !== host.id) add(effective(w, other), true)
    add(params)
  }
}

// Only reuse the stock, completely empty, single-owner placeholder.
// Never overwrite an edited, module-driven or shared subset.
export function emptySlot(w: Workflow, selected?: Block) {
  if (!selected || selected.version !== 1 || !['dataset', 'subset'].includes(selected.kind)) return
  const { outgoing, incoming, byId } = branchIndex(w)
  const owner =
    selected.kind === 'dataset' ? selected : byId.get(outgoing.get(selected.id)?.[0]?.target ?? '')
  if (owner?.kind !== 'dataset' || owner.version !== 1) return
  const children = siblings(w, owner.id)
  const empty = children[0]
  if (children.length !== 1 || empty?.kind !== 'subset' || empty.version !== 1) return
  if (selected.kind === 'subset' && selected !== empty) return
  if (
    empty.label ||
    empty.origin ||
    empty.drafts ||
    empty.inactive ||
    Object.entries(empty.params).some(
      ([key, value]) => key !== 'data.caption_format' || value !== 'auto',
    ) ||
    incoming.get(empty.id)?.length ||
    outgoing.get(empty.id)?.length !== 1
  )
    return
  return { owner, empty }
}

// Stage the entire operation on copies. Only the caller commits a single edit.
export function appendSubsets(
  w: Workflow,
  items: Entry[],
  target: string,
  name: string,
  toKey: DirectoryKey = (x) => x,
  datasetId?: string,
) {
  if (!items.length) throw Error(tx('没有可以添加的数据集'))
  const selected = target ? node(w, target) : undefined
  const slot = emptySlot(w, selected)
  const added = items.length - Number(!!slot)
  if (exceedsCapacity(w.nodes.length + added + Number(!target), w.edges.length + added))
    throw Error(tx('应用后将超出画布容量'))
  const nodes = w.nodes.slice(),
    edges = w.edges.slice()
  const host = target ? (slot?.owner ?? selected) : { ...newBlock('dataset', 310, 0), label: name }
  if (host?.kind !== 'dataset' || host.version !== 1)
    throw Error(tx('请选择「数据集处理」节点或新建整组数据集'))
  const add = directoryCheck(toKey)
  for (const other of siblings(w, host.id)) if (other) add(effective(w, other), true)
  for (const item of items) {
    if (Object.keys(item.params).some((k) => !subsetKeys.includes(k)))
      throw Error(tx('数据集包含与节点无关的参数'))
    add(item.params)
  }
  if (!target) place(nodes, host)
  if (slot)
    nodes[nodes.indexOf(slot.empty)] = {
      ...slot.empty,
      label: items[0].name,
      ...(datasetId ? { dataset_id: datasetId } : {}),
      params: { ...items[0].params },
    }
  const cards = items.slice(slot ? 1 : 0).map((item) => ({
    ...newBlock('subset', host.x - 308, host.y, { ...item.params }),
    label: item.name,
    ...(datasetId ? { dataset_id: datasetId } : {}),
  }))
  place(nodes, ...cards)
  for (const card of cards) edges.push(link(card.id, host.id, 'subset'))
  return { nodes, edges, selected: host.id }
}
