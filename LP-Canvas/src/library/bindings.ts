import { tx } from '../i18n/core.ts'
import type { Block, Params, Workflow } from '../flow/types.ts'
import type { Collection } from './collections.ts'
import { branchIndex } from '../flow/branches.ts'
import { detachImages } from '../flow/datasetEdits.ts'
import { modelKey, node, link, newBlock, offline, id } from '../flow/graph.ts'
import { parts, effective } from '../flow/modules.ts'
import { providers } from '../flow/valueLinks.ts'
import { changeModel, modelPaths } from '../flow/modelSwitch.ts'
import { height } from '../flow/visual.ts'
import {
  siblings,
  distinct,
  subsetKeys,
  datasetResource,
  datasetResourceKeys,
  newDataset,
  emptySlot,
  type DirectoryKey,
} from './subsets.ts'
import { place } from './placement.ts'
import { isTextSlider, pairedFields, sliderTarget } from '../flow/slider.ts'

export function pairGroup(params: Params = {}): Collection {
  return {
    paired: true,
    caption: String(params[sliderTarget] ?? ''),
    primary: 0,
    note: '',
    entries: pairedFields.map((key, i) => ({
      name: i ? tx('正向图片') : tx('负向图片'),
      params: { ...newDataset(), ...(params[key] ? { 'data.directory': params[key] } : {}) },
    })),
  }
}

export function applyPair(w: Workflow, group: Collection, target: string) {
  if (!group.paired || group.entries.length !== 2) throw Error(tx('请选择正负配对图片'))
  const values: Params = {}
  if (group.caption?.trim()) values[sliderTarget] = group.caption.trim()
  pairedFields.forEach((key, i) => {
    const ref = group.entries[i].params['data.directory']
    if (typeof ref !== 'string' || !ref) throw Error(tx('请重新选择两端目录'))
    values[key] = ref
  })
  const nodes = w.nodes.slice()
  if (target) {
    const i = nodes.findIndex((n) => n.id === target)
    const n = nodes[i]
    if (!n || n.kind !== 'slider' || isTextSlider(n.params)) throw Error(tx('目标节点需切换到配对图片'))
    const linked = providers(w, n)
    if (pairedFields.some((field) => linked.has(field)))
      throw Error(tx('目录由共享参数提供，请先断开对应连线'))
    if (linked.has(sliderTarget) || n.params[sliderTarget]) delete values[sliderTarget]
    nodes[i] = { ...n, params: { ...n.params, ...values } }
    return { nodes, edges: w.edges, selected: n.id }
  }
  const next = newBlock('slider', 0, 0, values)
  place(nodes, next)
  return { nodes, edges: w.edges, selected: next.id }
}

export type PresetKind = 'model' | 'dataset'
export { modelPaths }
const defaults = Object.values(offline.catalogs)[0].fields
const allowed = (kind: PresetKind) => (kind === 'model' ? [modelKey, ...modelPaths] : subsetKeys)
const accepts = (target: Block, kind: PresetKind) =>
  target.version === 1 && target.kind === (kind === 'model' ? 'model' : 'subset')

export function capture(w: Workflow, host: Block, kind: PresetKind): Params {
  if (!accepts(host, kind)) throw Error(tx('请选择匹配的节点'))
  if (parts(w, host).some((p) => p.invalid)) throw Error(tx('请先修复组件连线'))
  const params = effective(w, host)
  if (kind === 'dataset') {
    const saved = datasetResource(params)
    return saved['data.directory'] ? saved : { ...newDataset(), ...saved }
  }
  const values = Object.fromEntries(Object.entries(params).filter(([key]) => allowed(kind).includes(key)))
  values[modelKey] ??= 'moss_image_base'
  return values
}

export function captureSubsets(w: Workflow, host: Block): Collection {
  if (host.kind !== 'dataset' || host.version !== 1) throw Error(tx('请选择「数据集处理」节点'))
  const seen = new Set<string>()
  const entries = siblings(w, host.id).map((n, i) => {
    if (!n) throw Error(tx('请先修复「数据集」节点的连线'))
    const params = capture(w, n, 'dataset')
    const label = n.label?.trim().slice(0, 72) || tx('数据集 {0}', i + 1)
    let name = label,
      suffix = 1
    while (seen.has(name.normalize('NFKC').toLowerCase())) name = label + ' ' + ++suffix
    seen.add(name.normalize('NFKC').toLowerCase())
    return { name, params }
  })
  if (!entries.length) throw Error(tx('请先连接「数据集」节点'))
  return { primary: 0, note: '', entries }
}

// Split changed inputs before switching models. The copy now belongs to a
// single base, so changeModel can store the original paths in its draft.
function isolate(w: Workflow, host: Block, keys: string[], p: Params) {
  const { incoming, outgoing } = branchIndex(w)
  const switching = host.kind === 'model' && (host.params[modelKey] ?? 'moss_image_base') !== p[modelKey]
  const keep = new Set<string>()
  let graph = w
  for (const slot of parts(w, host)) {
    if (slot.invalid) throw Error(tx('请先修复组件连线'))
    const src = slot.source
    if (!src || (outgoing.get(src.id)?.length ?? 0) <= 1) continue
    const fields = slot.fields.filter((key) => keys.includes(key))
    if (!fields.length) continue
    const current = effective(w, src)
    if (!switching && fields.every((key) => current[key] === p[key])) {
      for (const key of fields) keep.add(key)
      continue
    }
    if (graph === w) graph = { ...w, nodes: w.nodes.slice(), edges: w.edges.slice() }
    const copy = { ...src, id: id(), group: undefined, y: src.y + height(src) + 30 }
    place(graph.nodes, copy)
    const index = graph.edges.findIndex(
      (e) => e.source === src.id && e.target === host.id && e.port === slot.kind,
    )
    if (index < 0) throw Error(tx('请先修复组件连线'))
    graph.edges[index] = { ...graph.edges[index], source: copy.id }
    for (const edge of incoming.get(src.id) ?? []) graph.edges.push({ ...edge, target: copy.id })
  }
  if (switching) graph = { ...graph, nodes: changeModel(graph, host, String(p[modelKey])) }
  return { graph, keep }
}

function write(source: Workflow, target: Block, keys: string[], p: Params) {
  const { graph, keep } = isolate(source, target, keys, p)
  const host = node(graph, target.id)!
  const nodes = graph.nodes.slice(),
    edges = graph.edges.slice()
  const owners = new Map<string, Block>()
  for (const slot of parts(graph, host))
    if (slot.source) for (const key of slot.fields) owners.set(key, slot.source)
  const replace = (b: Block) => {
    nodes[nodes.findIndex((n) => n.id === b.id)] = b
  }
  const staged = new Map<string, Block>()
  for (const key of keys) {
    if (keep.has(key)) continue
    const owner = owners.get(key) ?? host
    const source = providers(graph, owner).get(key)
    if (source) {
      const value = p[key] ?? defaults[key].default
      if (source.params[key] === value) continue
      if (edges.filter((e) => e.source === source.id).length > 1) {
        const copy = {
          ...source,
          id: id(),
          group: undefined,
          params: { [key]: value },
          y: source.y + height(source) + 30,
        }
        place(nodes, copy)
        const i = edges.findIndex(
          (e) => e.source === source.id && e.target === owner.id && e.port === 'value',
        )
        edges[i] = { ...edges[i], source: copy.id }
      } else replace({ ...source, params: { [key]: value } })
      continue
    }
    let block = staged.get(owner.id)
    if (!block) {
      block = {
        ...owner,
        params: { ...owner.params },
        inactive: owner.inactive ? { ...owner.inactive } : undefined,
      }
      staged.set(owner.id, block)
    }
    delete block.inactive?.[key]
    if (key in p) block.params[key] = p[key]
    else delete block.params[key]
  }
  for (const next of staged.values()) replace(next)
  return { nodes, edges, selected: host.id }
}

export function applyPreset(
  w: Workflow,
  kind: PresetKind,
  params: Params,
  target: string,
  onlyDirectory = false,
  toKey: DirectoryKey = (x) => x,
) {
  const keys = allowed(kind)
  if (Object.keys(params).some((k) => !keys.includes(k))) throw Error(tx('资源包含与节点无关的参数'))
  if (kind === 'model' && !offline.catalogs[String(params[modelKey]) + '/lora'])
    throw Error(tx('当前画布不支持此底模'))
  if (kind === 'dataset' && !params['data.directory']) throw Error(tx('数据目录已丢失'))
  const host = target ? node(w, target) : undefined
  if (target && (!host || host.version !== 1)) throw Error(tx('目标节点已更改，请重新选择'))
  if (host && kind === 'dataset') {
    const actual =
      onlyDirectory && host.kind === 'subset'
        ? { ...effective(w, host), 'data.directory': params['data.directory'] }
        : params
    distinct(w, host, actual, toKey)
  }
  if (!host || (host.kind === 'dataset' && kind === 'dataset')) {
    const nodes = w.nodes.slice()
    const card = newBlock(kind === 'model' ? 'model' : 'subset', host ? host.x - 308 : 0, host?.y ?? 0, {
      ...params,
    })
    place(nodes, card)
    return {
      nodes,
      edges: host ? [...w.edges, link(card.id, host.id, 'subset')] : w.edges,
      selected: card.id,
    }
  }
  if (!accepts(host, kind)) throw Error(tx('目标节点不匹配'))
  if (kind === 'model') return write(w, host, keys, params)
  const current = effective(w, host)
  const maskKeys = ['data.mask_directory', 'data.mask_invert', 'data.mask_floor']
  if (onlyDirectory) {
    if (current['data.directory'] === params['data.directory'])
      return write(w, host, ['data.directory'], params)
    const next = { ...current, 'data.directory': params['data.directory'] }
    detachImages(next)
    return write(
      w,
      host,
      ['data.directory', 'data.edits', ...(current['data.mask_directory'] ? maskKeys : [])],
      next,
    )
  }
  if (params['data.mask_directory'] && current['data.alpha_mask'])
    throw Error(tx('请先在工作流中关闭透明蒙版，再接入独立蒙版目录'))
  if (params['data.caption_format'] === 'layout_json' && current['data.flip'] === true)
    throw Error(tx('布局 JSON 不支持水平翻转，请先在工作流中关闭此数据集的水平翻转'))
  const clearMask = current['data.mask_directory'] && !params['data.mask_directory']
  return write(
    w,
    host,
    emptySlot(w, host)
      ? keys
      : clearMask
        ? [...new Set([...datasetResourceKeys, ...maskKeys])]
        : datasetResourceKeys,
    params,
  )
}
