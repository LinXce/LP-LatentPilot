import type { Block, Params, Workflow, Value } from '../flow/types.ts'
import { branchIndex } from '../flow/branches.ts'
import { modelKey, node, link, newBlock, offline, id } from '../flow/graph.ts'
import { parts, effective } from '../flow/modules.ts'
import { providers } from '../flow/valueLinks.ts'
import { changeModel, modelPaths } from '../flow/modelSwitch.ts'
import { height, width } from '../flow/visual.ts'

export type PresetKind = 'model' | 'dataset'
export { modelPaths }
const defaults = Object.values(offline.catalogs)[0].fields
export const subsetKeys = Object.keys(defaults).filter((k) => defaults[k].owner === 'subset')
const allowed = (kind: PresetKind) => (kind === 'model' ? [modelKey, ...modelPaths] : subsetKeys)
const accepts = (target: Block, kind: PresetKind) =>
  target.version === 1 && target.kind === (kind === 'model' ? 'model' : 'subset')

export function capture(w: Workflow, host: Block, kind: PresetKind): Params {
  if (!accepts(host, kind)) throw Error('请选择匹配的节点')
  if (parts(w, host).some((p) => p.invalid)) throw Error('请先修复组件连线')
  const params = effective(w, host)
  const values = Object.fromEntries(Object.entries(params).filter(([key]) => allowed(kind).includes(key)))
  if (kind === 'model') values[modelKey] ??= 'moss_image_base'
  return values
}

function place(nodes: Block[], card: Block) {
  const sameColumn = nodes.filter((n) => card.x < n.x + width(n) + 32 && card.x + width(card) + 32 > n.x)
  for (const n of sameColumn.sort((a, b) => a.y - b.y)) {
    if (card.y + height(card) + 28 <= n.y) break
    card.y = Math.max(card.y, n.y + height(n) + 28)
  }
  nodes.push(card)
}

function distinct(w: Workflow, host: Block, directory: Value) {
  const { incoming, outgoing, byId } = branchIndex(w)
  const sets =
    host.kind === 'dataset'
      ? [host.id]
      : (outgoing.get(host.id) ?? []).filter((e) => e.port === 'subset').map((e) => e.target)
  for (const dst of sets)
    for (const e of incoming.get(dst) ?? []) {
      if (e.port !== 'subset' || e.source === host.id) continue
      const other = byId.get(e.source)
      if (other && effective(w, other)['data.directory'] === directory)
        throw Error('这个数据集中已经有相同目录，请选择其他子集或目录')
    }
}

// Split changed inputs before switching models. The copy now belongs to a
// single base, so changeModel can store the original paths in its draft.
function isolate(w: Workflow, host: Block, keys: string[], p: Params) {
  const { incoming, outgoing } = branchIndex(w)
  const switching = host.kind === 'model' && (host.params[modelKey] ?? 'moss_image_base') !== p[modelKey]
  const keep = new Set<string>()
  let graph = w
  for (const slot of parts(w, host)) {
    if (slot.invalid) throw Error('请先修复组件连线')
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
    if (index < 0) throw Error('请先修复组件连线')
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
) {
  const keys = allowed(kind)
  if (Object.keys(params).some((k) => !keys.includes(k))) throw Error('资源包含与节点无关的参数')
  if (kind === 'model' && !offline.catalogs[String(params[modelKey]) + '/lora'])
    throw Error('当前画布不支持此底模')
  if (kind === 'dataset' && !params['data.directory']) throw Error('数据目录已丢失')
  const host = target ? node(w, target) : undefined
  if (target && (!host || host.version !== 1)) throw Error('目标节点已更改，请重新选择')
  if (host && kind === 'dataset') distinct(w, host, params['data.directory'])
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
  if (!accepts(host, kind)) throw Error('目标节点不匹配')
  return write(w, host, kind === 'dataset' && onlyDirectory ? ['data.directory'] : keys, params)
}
