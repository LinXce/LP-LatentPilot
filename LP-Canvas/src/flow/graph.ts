import { tx } from '../i18n/core.ts'
import { bindingIssue, providers, grouped, groupScope, withValues } from './valueLinks.ts'
import { policies, validateOperatorRoutes } from './acceleration.ts'
import { multiKey, sizeKeys } from './size.ts'
import { validEdits } from './datasetEdits.ts'
import { isRateTable, rateIssue } from './blockRates.ts'
import { branchIndex, targetFor } from './branches.ts'
import { isSinkLink, migrateSaveLinks } from './outputLinks.ts'
import { validPrompt, promptKey } from './promptRows.ts'
import { exceedsCapacity, fitsWorkflow } from './workflowSize.ts'
import { maxCardWidth, minCardWidth, validCardScale } from './dimensions.ts'
import { fieldAdapter } from './methods.ts'
import { offline, modelKey, adapterKey } from './catalog.ts'
import { sliderMode, sliderDefault } from './slider.ts'
import type { Block, Catalog, Link, Params, Pin, Snapshot, Spec, Workflow } from './types.ts'

export { offline, modelKey, adapterKey }
const inputTypes = new Map(
  Object.values(offline.catalogs).flatMap((c) =>
    Object.entries(c.fields).map(([k, f]) => [k, f.type] as const),
  ),
)
export const id = () => crypto.randomUUID().replaceAll('-', '')
// Omission has legacy meaning in native TOML. New and reset nodes must opt out explicitly.
const outputDefaults: Readonly<Params> = { 'output.export_ema': false }
export const resetOverride = (key: string) =>
  key === 'data.caption_format'
    ? 'auto'
    : key === sliderMode
      ? sliderDefault
      : Object.hasOwn(outputDefaults, key)
        ? outputDefaults[key]
        : undefined
export const newBlock = (kind: string, x: number, y: number, params: Params = {}, key = id()): Block => ({
  id: key,
  kind,
  version: 1,
  x,
  y,
  params:
    kind === 'output'
      ? { ...outputDefaults, ...params }
      : kind === 'slider'
        ? { [sliderMode]: sliderDefault, ...params }
        : params,
  ...(kind === 'runtime' ? { acceleration: 'auto' as const } : {}),
})
export function blank(name = tx('未命名工作流')): Workflow {
  return { id: id(), format: 1, name, revision: 1, target: '', nodes: [], edges: [] }
}
export function example(): Workflow {
  const w = blank(tx('MOSS 单任务'))
  w.target = 'train'
  w.nodes = [
    newBlock('model', 0, 0, { [modelKey]: 'moss_image_base' }, 'model'),
    newBlock('adapter', 310, 0, { [adapterKey]: 'lora' }, 'adapter'),
    newBlock('subset', 0, 230, { 'data.caption_format': 'auto' }, 'subset'),
    newBlock('dataset', 310, 230, {}, 'dataset'),
    newBlock('train', 640, 110, {}, 'train'),
    newBlock('output', 1000, 110, { 'output.name': 'moss-study' }, 'output'),
  ]
  w.edges = [
    link('model', 'adapter', 'base'),
    link('adapter', 'train', 'adapted'),
    link('subset', 'dataset', 'subset'),
    link('dataset', 'train', 'data'),
    link('train', 'output', 'output'),
  ]
  return w
}
export const link = (source: string, target: string, port: string, out = port): Link => ({
  source,
  target,
  port,
  out,
})
export const edgeKey = (e: Link) => [e.source, e.out, e.target, e.port].join(':')
export function restoreEdge(w: Workflow, key: string) {
  if (!key || w.edges.some((e) => edgeKey(e) === key)) return key
  const previous = w.edges.find(
    (e) => isSinkLink(e) && edgeKey({ ...e, source: e.target, target: e.source }) === key,
  )
  return previous ? edgeKey(previous) : ''
}
export const node = (w: Workflow, key: string) => w.nodes.find((n) => n.id === key)
export function before(w: Workflow, to: string, port: string) {
  const { incoming, byId } = branchIndex(w)
  return byId.get(incoming.get(to)?.find((e) => e.port === port)?.source ?? '')
}
export function modelChain(w: Workflow, to: string) {
  const stages: Block[] = []
  const seen = new Set([to])
  let adapter = before(w, to, 'adapted')
  while (adapter?.kind === 'train_stage') {
    if (seen.has(adapter.id)) return { stages: [], adapter: undefined }
    seen.add(adapter.id)
    stages.push(adapter)
    adapter = before(w, adapter.id, 'adapted')
  }
  return { stages: stages.reverse(), adapter }
}
export const staged = (w: Workflow, n: Block) =>
  n.kind === 'train' &&
  (before(w, n.id, 'adapted')?.kind === 'train_stage' || before(w, n.id, 'data')?.kind === 'data_schedule')
export function upstream(w: Workflow, target = w.target): Set<string> {
  const result = new Set<string>()
  const { parents } = branchIndex(w)
  const todo = [target]
  while (todo.length) {
    const current = todo.pop()!
    if (result.has(current)) continue
    result.add(current)
    for (const edge of parents.get(current) ?? []) todo.push(edge.source)
  }
  return result
}
// Layer controls still have a model before a branch gets a training target.
function detached(w: Workflow, focus: Block) {
  const { outgoing, byId } = branchIndex(w)
  const seen = new Set<string>()
  const todo = [focus.id]
  while (todo.length) {
    const id = todo.pop()!
    if (seen.has(id)) continue
    seen.add(id)
    const n = byId.get(id)
    if (!n) continue
    if (n.kind === 'model') return { model: n }
    if (['new_lora', 'adapter', 'statistics'].includes(n.kind))
      return { adapter: n, model: before(w, id, 'base') }
    for (const e of outgoing.get(id) ?? []) todo.push(e.target)
  }
}
export function selection(w: Workflow, focus?: Block) {
  const active =
    (focus?.kind === 'train_stage' ? modelChain(w, focus.id).adapter : undefined) ??
    modelChain(w, targetFor(w, focus)).adapter
  let adapter = active
  if (focus?.kind === 'adapter' || focus?.kind === 'new_lora') adapter = focus
  const local = focus && !branchIndex(w).targets.has(focus.id) ? detached(w, focus) : undefined
  if (local?.adapter) adapter = local.adapter
  const model = focus?.kind === 'model' ? focus : (local?.model ?? before(w, active?.id ?? '', 'base'))
  const base = model?.params[modelKey],
    method = ['layers', 'new_lora', 'lora_init', 'layer_group', 'calibration'].includes(focus?.kind ?? '')
      ? 'lora'
      : adapter?.params[adapterKey]
  return [typeof base === 'string' ? base : 'moss_image_base', typeof method === 'string' ? method : 'lora']
}
// Preserve catalog identity for the field cache without mutating the model's defaults.
const multiplierCatalogs = new WeakMap<Catalog, Catalog>()
export function branchCatalog(w: Workflow, n: Block, snapshot: Snapshot = offline): Catalog {
  const [model, method] = selection(w, n)
  const adapter = n.kind === 'value' ? (fieldAdapter(Object.keys(n.params)[0]) ?? method) : method
  const catalogs = snapshot.catalogs
  const pair = model + '/' + adapter
  const catalog = catalogs[pair] ?? offline.catalogs[pair] ?? Object.values(catalogs)[0]
  if (n.kind === 'optimizer' && withValues(w, n)['training.optimizer'] === 'prodigy') {
    const cached = multiplierCatalogs.get(catalog)
    if (cached) return cached
    const key = 'training.learning_rate'
    const field = catalog.fields[key]
    if (field) {
      const rate = { ...field, default: 1, editorLabel: tx('学习率倍率') }
      const result = { ...catalog, fields: { ...catalog.fields, [key]: rate } }
      multiplierCatalogs.set(catalog, result)
      return result
    }
  }
  return catalog
}
// Use the destination's model and adapter for both previews and actual connections.
export function valueInputIssue(w: Workflow, src: Block, dst: Block, specs: Record<string, Spec>) {
  const fields = offline.catalogs[selection(w, dst).join('/')]?.fields ?? {}
  return bindingIssue(w, src, dst, specs, fields)
}
export function connect(w: Workflow, a: Pin, b: Pin, specs: Record<string, Spec>): Link[] {
  if (a.side === b.side) throw Error(tx('请连接输出和输入端口'))
  const [from, to] = a.side === 'out' ? [a, b] : [b, a]
  const src = node(w, from.node),
    dst = node(w, to.node)
  const output = src && specs[src.kind]?.outputs.find((s) => s.id === from.id)
  const input = dst && specs[dst.kind]?.inputs.find((s) => s.id === to.id)
  if (!output || !input || !input.types.includes(output.id)) throw Error(tx('两个端口的数据类型不匹配'))
  if (
    to.id === 'subset' &&
    w.edges.some(
      (e) =>
        e.target === to.node &&
        e.port === 'subset' &&
        e.source !== from.node &&
        (src?.kind === 'slider' || node(w, e.source)?.kind === 'slider'),
    )
  )
    throw Error(tx('Slider LoRA 要单独连接，请先断开「数据集处理」的其他数据源'))
  if (
    dst &&
    ((to.id === 'layers' && grouped(w, dst)) ||
      (to.id === 'group' &&
        (before(w, dst.id, 'layers') || groupScope.some((k) => providers(w, dst).has(k)))))
  )
    throw Error(tx('分组与独立训练范围不能共用，请把选择器连接到分层训练策略'))
  if (src && dst && to.id === 'value') {
    const issue = valueInputIssue(w, src, dst, specs)
    if (issue) throw Error(issue)
  }
  if (dst && specs[to.id]?.module?.fields.some((k) => providers(w, dst).has(k)))
    throw Error(tx('该参数已共享，请在参数面板执行拆分以保留连线'))
  const edge = link(from.node, to.node, to.id, from.id)
  const save = isSinkLink(edge)
  if (upstream(w, save ? to.node : from.node).has(save ? from.node : to.node))
    throw Error(tx('不能形成循环连接'))
  if (w.edges.some((e) => edgeKey(e) === edgeKey(edge))) throw Error(tx('这些端口已经相连'))
  // A task has exactly one policy. A policy can serve multiple tasks.
  if (save)
    return [
      ...w.edges.filter((e) => !(e.source === from.node && e.out === edge.out && isSinkLink(e))),
      edge,
    ]
  const edges = [...w.edges.filter((e) => input.many || e.target !== to.node || e.port !== to.id), edge]
  if (dst && ['runtime', 'precision', 'kernels'].includes(dst.kind))
    validateOperatorRoutes({ ...w, edges }, specs)
  return edges
}
export function readWorkflow(raw: string): Workflow {
  if (!fitsWorkflow(raw)) throw Error(tx('工作流超过 2 MiB'))
  const w: Workflow = JSON.parse(raw)
  const valid = (s: unknown) =>
    typeof s === 'string' && /^[a-zA-Z0-9_-]{1,96}$/.test(s) && !Object.hasOwn(Object.prototype, s)
  if (!w || w.format !== 1) throw Error(tx('工作流格式不兼容，已保留当前草稿和原文件'))
  if (
    !Array.isArray(w.nodes) ||
    !Array.isArray(w.edges) ||
    exceedsCapacity(w.nodes.length, w.edges.length) ||
    !valid(w.id) ||
    typeof w.name !== 'string' ||
    !Number.isSafeInteger(w.revision) ||
    typeof w.target !== 'string'
  )
    throw Error(tx('工作流格式或大小不正确'))
  function paramsOk(p: Params) {
    return (
      p &&
      typeof p === 'object' &&
      !Array.isArray(p) &&
      Object.entries(p).every(([key, value]) => {
        if (!/^[\w.-]{1,128}$/.test(key) || Object.hasOwn(Object.prototype, key)) return false
        const type = inputTypes.get(key)
        if (key === 'data.edits') return validEdits(value)
        if (key === 'lora.block_ranks')
          return (
            Array.isArray(value) &&
            value.length <= 4096 &&
            value.every((v) => typeof v === 'number' && Number.isInteger(v) && v >= 0 && v <= 256)
          )
        if (isRateTable(key)) return !rateIssue(value)
        if (type === 'list')
          return (
            Array.isArray(value) &&
            value.every((v) =>
              key.endsWith('.blocks') || key === multiKey
                ? Number.isSafeInteger(v)
                : typeof v === 'string' || (key === promptKey && validPrompt(v)),
            )
          )
        if (type === 'str') return typeof value === 'string'
        if (type === 'bool') return typeof value === 'boolean'
        if (type === 'int' || type === 'float') return typeof value === 'number' && Number.isFinite(value)
        if (Array.isArray(value))
          return value.every((v) => typeof v === 'string' || Number.isSafeInteger(v))
        if (typeof value === 'number') return Number.isFinite(value)
        return typeof value === 'string' || typeof value === 'boolean'
      })
    )
  }
  if (
    (w.note !== undefined && typeof w.note !== 'string') ||
    (w.canvas !== undefined && typeof w.canvas !== 'string')
  )
    throw Error(tx('工作流说明或版本不正确'))
  if (
    (w.engine !== undefined && typeof w.engine !== 'string') ||
    (w.from_run !== undefined && !valid(w.from_run))
  )
    throw Error(tx('引擎版本或来源编号不正确'))
  const ids = new Set<string>()
  for (const n of w.nodes) {
    if (
      !n ||
      !valid(n.id) ||
      !valid(n.kind) ||
      (n.dataset_id !== undefined && (n.kind !== 'subset' || !valid(n.dataset_id))) ||
      ids.has(n.id) ||
      !Number.isInteger(n.version) ||
      !n.params ||
      typeof n.params !== 'object' ||
      Array.isArray(n.params) ||
      ![n.x, n.y].every((v) => Number.isFinite(v) && Math.abs(v) < 1e7)
    )
      throw Error(tx('节点数据异常或编号重复'))
    const spec = offline.capabilities.nodes[n.kind]
    if (
      n.acceleration !== undefined &&
      (n.kind !== 'runtime' ||
        typeof n.acceleration !== 'string' ||
        !Object.hasOwn(policies, n.acceleration))
    )
      throw Error(tx('无效的训练加速策略'))
    if (n.bundle !== undefined) {
      const b = n.bundle
      if (
        !valid(n.group) ||
        !b ||
        typeof b.name !== 'string' ||
        !b.name.trim() ||
        b.name.length > 120 ||
        typeof b.compact !== 'boolean' ||
        !Array.isArray(b.fields) ||
        b.fields.length > 512 ||
        b.fields.some((k) => typeof k !== 'string' || !/^[a-z][a-z0-9_.]{0,127}$/.test(k)) ||
        new Set(b.fields).size !== b.fields.length
      )
        throw Error(tx('子工作流名称、分组或常用参数无效'))
    }
    if (
      (n.label !== undefined && typeof n.label !== 'string') ||
      (n.group !== undefined && typeof n.group !== 'string') ||
      (n.folded !== undefined && typeof n.folded !== 'boolean') ||
      (n.card_scale !== undefined && !validCardScale(n.card_scale)) ||
      (n.card_width !== undefined &&
        !(
          Number.isInteger(n.card_width) &&
          n.card_width >= minCardWidth(n) &&
          n.card_width <= maxCardWidth
        )) ||
      (n.card_rows !== undefined &&
        n.card_rows !== 'all' &&
        !(Number.isSafeInteger(n.card_rows) && n.card_rows > 0))
    )
      throw Error(tx('节点外观信息不完整'))
    if (spec && spec.version === n.version) {
      if (
        !paramsOk(n.params) ||
        (n.inactive !== undefined && !paramsOk(n.inactive)) ||
        (n.drafts !== undefined &&
          (!n.drafts ||
            typeof n.drafts !== 'object' ||
            Array.isArray(n.drafts) ||
            !Object.entries(n.drafts).every(([k, p]) => valid(k) && paramsOk(p))))
      )
        throw Error(tx('节点参数或草稿格式不正确'))
      if (sizeKeys.filter((key) => key in n.params).length > 1)
        throw Error(tx('分辨率、MP 和多分辨率只能设置一个'))
      if (
        n.origin !== undefined &&
        (!n.origin ||
          !valid(n.origin.run_id) ||
          typeof n.origin.asset !== 'string' ||
          typeof n.origin.sha256 !== 'string' ||
          !Number.isSafeInteger(n.origin.step) ||
          typeof n.origin.ema !== 'boolean')
      )
        throw Error(tx('恢复来源标记不完整'))
      if (
        (n.subset_defaults !== undefined && !paramsOk(n.subset_defaults)) ||
        (n.subset_keys !== undefined &&
          (!n.subset_keys ||
            typeof n.subset_keys !== 'object' ||
            Array.isArray(n.subset_keys) ||
            !Object.entries(n.subset_keys).every(
              ([k, v]) => valid(k) && Array.isArray(v) && v.every((t) => typeof t === 'string'),
            )))
      )
        throw Error(tx('数据集参数不正确'))
      if (n.subset_list !== undefined && typeof n.subset_list !== 'boolean')
        throw Error(tx('数据集列表标记不正确'))
    }
    ids.add(n.id)
  }
  const links = new Set<string>()
  for (const e of w.edges) {
    if (!e || !ids.has(e.source) || !ids.has(e.target) || !valid(e.port) || !valid(e.out))
      throw Error(tx('连接引用了不存在的节点或端口'))
  }
  migrateSaveLinks(w)
  for (const e of w.edges) {
    const k = edgeKey(e)
    if (links.has(k)) throw Error(tx('存在重复连线'))
    links.add(k)
  }
  if (
    w.view &&
    (![w.view.x, w.view.y, w.view.zoom].every(Number.isFinite) ||
      Math.max(Math.abs(w.view.x), Math.abs(w.view.y)) > 1e8 ||
      w.view.zoom < 0.14 ||
      w.view.zoom > 3)
  )
    delete w.view
  if (w.viewport && ![w.viewport.w, w.viewport.h].every((v) => Number.isFinite(v) && v > 0))
    delete w.viewport
  return w
}
