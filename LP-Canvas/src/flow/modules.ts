import { tx } from '../i18n/core.ts'
import { enabled, muonPrecisionKeys, operatorKeys } from './conditional.ts'
import { branchIndex } from './branches.ts'
import {
  directKernel,
  operatorSource,
  routeConflict,
  validateOperatorRoutes,
  mayPlanBF16,
} from './acceleration.ts'
import { epochs } from './duration.ts'
import { warmupRatio, warmupSteps, warmupKey } from './warmup.ts'
import { branchCatalog, link, newBlock, offline } from './graph.ts'
import { freeColumnY, height } from './dimensions.ts'
import { grouped, groupScope } from './valueLinks.ts'
import type { Block, Params, Spec, Workflow } from './types.ts'

export type Specs = Record<string, Spec>
const bundled = offline.capabilities.nodes
const conditionalOperators = new Set([
  'runtime.kernel_mode',
  ...operatorKeys,
  ...muonPrecisionKeys,
  'training.muon_batch',
  'training.muon_update',
  'training.adamw_update',
])

export { acceptsField } from './valueLinks.ts'
import { providers, providedKeys, withValues } from './valueLinks.ts'

export function parts(w: Workflow, host: Block, specs: Specs = bundled) {
  const spec = specs[host.kind]
  if (!spec || spec.version !== host.version || !spec.inputs.some((p) => p.module)) return []
  const { incoming, byId } = branchIndex(w)
  const edges = incoming.get(host.id)
  const slots = spec.inputs.flatMap((pin) => {
    const kind = pin.id
    const part = specs[kind]?.module
    if (
      !pin.module ||
      !part ||
      (part.host !== host.kind &&
        !part.hosts?.includes(host.kind) &&
        !(host.kind === 'layer_group' && kind === 'layers'))
    )
      return []
    if (kind === 'layers' && grouped(w, host)) return []
    const matches = edges?.filter((e) => e.port === kind)
    const edge = matches?.[0]
    const source = edge && byId.get(edge.source)
    const valid =
      source &&
      matches?.length === 1 &&
      source.kind === kind &&
      source.version === specs[kind].version &&
      edge?.out === kind
    const conflict = routeConflict(w, host, kind, part.fields)
    return [
      {
        kind,
        fields: part.fields,
        source: valid ? source : undefined,
        invalid: (!!edge && !valid) || conflict,
      },
    ]
  })
  if (host.kind === 'runtime') {
    const precision = slots.find((p) => p.kind === 'precision')
    const direct = new Set(slots.flatMap((p) => (p.source && directKernel(p.kind) ? p.fields : [])))
    if (precision && direct.size) precision.fields = precision.fields.filter((k) => !direct.has(k))
  }
  return slots
}

export function partSeed(w: Workflow, host: Block, kind: string) {
  return (host.kind === 'runtime' && directKernel(kind) && operatorSource(w, host)) || host
}

// Keep the compact values in the local draft. Only the connected source owns a
// field in the engine request, even when that source uses an implicit default.
export function inlineParams(w: Workflow, host: Block, specs: Specs = bundled) {
  const bound = parts(w, host, specs).filter((p) => p.source)
  const reused = providers(w, host)
  const legacyEpochs = host.kind === 'train' && host.params[epochs] === 0
  const dualWarmup =
    warmupSteps in host.params &&
    warmupRatio in host.params &&
    (host.params[warmupSteps] === 0 || host.params[warmupRatio] === 0)
  if (!bound.length && !reused.size && !grouped(w, host) && !legacyEpochs && !dualWarmup) return host.params
  const result = { ...host.params }
  if (legacyEpochs) delete result[epochs]
  if (dualWarmup) delete result[warmupKey(result) === warmupSteps ? warmupRatio : warmupSteps]
  if (grouped(w, host)) for (const key of groupScope) delete result[key]
  for (const key of providedKeys(reused)) delete result[key]
  for (const part of bound) for (const key of part.fields) delete result[key]
  return result
}

export function effective(w: Workflow, host: Block, specs: Specs = bundled) {
  const linked = parts(w, host, specs).filter((p) => p.source)
  const values = withValues(w, host)
  if (!linked.length && !grouped(w, host)) return values
  const result = { ...values }
  if (grouped(w, host)) for (const key of groupScope) delete result[key]
  for (const { source, fields } of linked) {
    const child = effective(w, source!, specs)
    for (const key of fields) {
      if (key in child) result[key] = child[key]
      else delete result[key]
    }
  }
  return result
}

const pick = (values: Params | undefined, keys: string[]) =>
  Object.fromEntries(Object.entries(values ?? {}).filter(([k]) => keys.includes(k)))

// Dragging an input into empty space and splitting from the panel must start
// with the same settings, including hidden values from conditional fields.
export function makePart(source: Block, kind: string, fields: string[], x: number, y: number) {
  const child = newBlock(kind, x, y, pick(source.params, fields))
  const inactive = pick(source.inactive, fields)
  // A standalone policy is shareable across different modes. Expose the
  // parked choice when splitting a deterministic precision node.
  if (kind === 'kernels' && !('runtime.kernel_mode' in child.params) && 'runtime.kernel_mode' in inactive) {
    child.params['runtime.kernel_mode'] = inactive['runtime.kernel_mode']
    delete inactive['runtime.kernel_mode']
  }
  if (Object.keys(inactive).length) child.inactive = inactive
  // Preserve explicit resets (an empty profile) as well as edited values.
  if (source.drafts)
    child.drafts = Object.fromEntries(
      Object.entries(source.drafts).map(([key, values]) => [key, pick(values, fields)]),
    )
  return child
}

// Find a free spot on the input side without rearranging existing nodes.
export function expandParts(w: Workflow, host: Block, specs: Specs, only?: string) {
  const slots = parts(w, host, specs).filter((p) => !p.source && !p.invalid && (!only || p.kind === only))
  if (!slots.length) throw Error(tx('没有可拆分的组件'))
  const nodes = w.nodes.slice(),
    edges = w.edges.slice()
  const splitting = new Set(slots.flatMap((p) => (directKernel(p.kind) ? p.fields : [])))
  let y = host.y - Math.max(0, slots.length - 1) * 112
  for (const slot of slots) {
    const kind = slot.kind
    const fields = kind === 'precision' ? slot.fields.filter((k) => !splitting.has(k)) : slot.fields
    const child = makePart(partSeed(w, host, kind), kind, fields, host.x - 306, y)
    child.y = freeColumnY(nodes, child)
    y = child.y + height(child) + 30
    nodes.push(child)
    const shared = providers(w, host)
    for (const k of fields) {
      const src = shared.get(k)
      if (!src) continue
      const i = edges.findIndex((e) => e.source === src.id && e.target === host.id && e.port === 'value')
      if (i !== -1) edges[i] = { ...edges[i], target: child.id }
    }
    edges.push(link(child.id, host.id, kind))
  }
  if (['runtime', 'kernels', 'precision'].includes(host.kind))
    validateOperatorRoutes({ ...w, nodes, edges }, specs)
  return { nodes, edges }
}

// A compact runtime can expose its compute and policy sockets in one undo step.
export function exposeKernels(w: Workflow, runtime: Block, specs: Specs) {
  if (runtime.kind !== 'runtime' || specs.kernels?.module?.host !== 'precision')
    throw Error(tx('当前引擎不支持独立融合算子'))
  let next = w
  let precision = parts(w, runtime, specs).find((p) => p.kind === 'precision')?.source
  if (!precision) {
    next = { ...w, ...expandParts(w, runtime, specs, 'precision') }
    precision = next.nodes.at(-1)!
  }
  const existing = parts(next, precision, specs).find((p) => p.kind === 'kernels')?.source
  if (existing) return { nodes: w.nodes, edges: w.edges, selected: existing.id }
  const change = expandParts(next, precision, specs, 'kernels')
  return { ...change, selected: change.nodes.at(-1)!.id }
}

export function mergeParts(w: Workflow, host: Block, specs: Specs, only?: string, snapshot = offline) {
  const selected = parts(w, host, specs).filter((p) => p.source && (!only || p.kind === only))
  if (!selected.length) throw Error(tx('没有可合并的组件'))
  // A direct operator merged back into an older tree belongs to the surviving
  // precision/kernels component. Never edit another branch's shared settings.
  let destination = host
  if (host.kind === 'runtime' && only && directKernel(only)) {
    const parent = operatorSource(w, host)
    if (parent) {
      const precision = parts(w, host, specs).find((p) => p.kind === 'precision')!.source!
      if ([precision, parent].some((n) => (branchIndex(w).outgoing.get(n.id)?.length ?? 0) > 1))
        throw Error(tx('计算或融合设置由多个节点共用，请先拆分共享来源。'))
      destination = parent
    }
  }
  const params = { ...destination.params },
    inactive = { ...destination.inactive },
    drafts = { ...destination.drafts }
  const remove = new Set<string>(),
    ports = new Set<string>()
  const { outgoing, incoming } = branchIndex(w)
  for (const { kind, fields: assigned, source } of selected) {
    const child = source!
    // A direct operator may already have taken a local override before the
    // precision group was split. Only replace its fallback if the group has one.
    const fields =
      kind === 'precision'
        ? specs[kind].module!.fields.filter(
            (k) =>
              assigned.includes(k) ||
              k in child.params ||
              Object.hasOwn(child.inactive ?? {}, k) ||
              Object.values(child.drafts ?? {}).some((draft) => Object.hasOwn(draft, k)),
          )
        : assigned
    if (incoming.get(child.id)?.some((e) => e.port !== 'value'))
      throw Error(tx('请先在「{0}」合并下一级组件', tx(specs[kind].title)))
    if (incoming.has(child.id)) throw Error(tx('组件接有共享参数，请先断开共享参数连线再合并'))
    if (Object.keys(child.params).some((k) => !fields.includes(k)))
      throw Error(tx('组件含有无法合并的参数，请检查工作流'))
    for (const k of fields) {
      delete params[k]
      delete inactive[k]
    }
    Object.assign(params, child.params)
    Object.assign(inactive, pick(child.inactive, fields))
    // Restore compact mode semantics on merge. Only park fields the user
    // just merged, without changing sibling providers or shared nodes.
    const switches = fields.filter((key) => conditionalOperators.has(key) && key in params)
    if (switches.length) {
      const merged = withValues(w, { ...destination, params })
      const defaults = branchCatalog(w, destination, snapshot).fields
      const planned = mayPlanBF16(w, destination, merged)
      for (const key of switches) {
        if (!enabled(key, merged, destination.kind, defaults, planned)) {
          inactive[key] = params[key]
          delete params[key]
        }
      }
    }
    for (const [key, values] of Object.entries(child.drafts ?? {})) {
      const profile = { ...drafts[key] }
      for (const k of fields) delete profile[k]
      drafts[key] = { ...profile, ...pick(values, fields) }
    }
    if (outgoing.get(child.id)?.length === 1) remove.add(child.id)
    ports.add(kind)
  }
  const next = {
    ...destination,
    params,
    inactive: Object.keys(inactive).length ? inactive : undefined,
    drafts: Object.keys(drafts).length ? drafts : undefined,
  }
  return {
    nodes: w.nodes.filter((n) => !remove.has(n.id)).map((n) => (n.id === destination.id ? next : n)),
    edges: w.edges.filter((e) => !(e.target === host.id && ports.has(e.port)) && !remove.has(e.target)),
  }
}
