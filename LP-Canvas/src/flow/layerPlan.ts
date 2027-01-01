import { tx } from '../i18n/core.ts'
import { branchIndex, users } from './branches.ts'
import { effective } from './modules.ts'
import { estimateLoRA, modelProfile } from './layers.ts'
import { branchCatalog, offline } from './graph.ts'
import type { Block, Params, Workflow, Snapshot } from './types.ts'

type Plan = { count: number; parameters: number; conflict?: string }

function projectionSet(p: Params, presets: Record<string, string[]>) {
  const projections = presets.all
  const mode = String(p['lora.targets'] ?? 'all')
  const names = mode === 'custom' ? p['lora.projections'] : Object.hasOwn(presets, mode) && presets[mode]
  if (!Array.isArray(names) || !names.length || names.length > projections.length) return
  const unique = new Set(names.map(String))
  if (unique.size === names.length && [...unique].every((k) => projections.includes(k))) return [...unique]
}

function rankOf(v: unknown, minimum = 1) {
  return typeof v === 'number' && Number.isInteger(v) && v >= minimum && v <= 256
}

// Actual model dimensions, allocator reserves and activations belong to preflight.
export function layerPlan(
  w: Workflow,
  host: Block,
  snapshot: Snapshot = offline,
  visit?: (count: number, rank: number, dimensions: [number, number]) => void,
  visitBlock?: (id: number, names: string[], rank: number, fixed: boolean) => void,
): Plan | undefined {
  if (host.kind !== 'new_lora' && host.kind !== 'adapter') return
  const layout = modelProfile(w, host, snapshot)
  if (!layout) return
  const base = layout.id + '/lora'
  const defaultRank =
    snapshot.catalogs[base]?.fields['lora.rank']?.default ??
    offline.catalogs[base]?.fields['lora.rank']?.default
  const p = effective(w, host)
  if ((p['components.adapter'] ?? 'lora') !== 'lora') return
  const ranks = p['lora.block_ranks'] ?? []
  if (!Array.isArray(ranks) || ranks.length > layout.depth || ranks.some((n) => !rankOf(n, 0))) return
  const { incoming, byId } = branchIndex(w)
  const groups = (incoming.get(host.id) ?? []).filter((edge) => edge.port === 'group')
  const mod = p['lora.mod_rank'] ?? 0
  if (!rankOf(mod, 0) || (mod && !layout.modulation)) return
  const [input, output] = layout.modulation ?? [0, 0]
  const plan: Plan = { count: mod ? 1 : 0, parameters: Number(mod) * (input + output) }
  if (mod) visit?.(1, Number(mod), [input, output])
  if (mod && p['lora.dora']) plan.parameters += output
  const layerIds = Array.from({ length: layout.depth }, (_, i) => i)
  const owner = new Map<string, number>()
  for (let i = 0; i < Math.max(1, groups.length); i++) {
    const group = groups.length ? byId.get(groups[i].source) : host
    if (!group || (groups.length && group.kind !== 'layer_group')) return
    const item = group === host ? p : effective(w, group)
    const rank = item['lora.rank'] ?? p['lora.rank'] ?? defaultRank
    const names = projectionSet(item, layout.targets)
    const blocks = item['lora.blocks'] ?? []
    if (!rankOf(rank) || !names || !Array.isArray(blocks) || blocks.length > layerIds.length) return
    const ids = blocks.length ? blocks.map(Number) : layerIds
    if (
      !ids.every((id) => Number.isInteger(id) && id >= 0 && id < layout.depth) ||
      new Set(ids).size !== ids.length
    )
      return
    if (groups.length > 1) {
      for (const layer of ids) {
        for (const name of names) {
          const key = layer + '/' + name
          const prev = owner.get(key)
          if (prev)
            return {
              count: 0,
              parameters: 0,
              conflict: tx('第 {0} 组和第 {1} 组重复选择第 {2} 层的 {3}', prev, i + 1, layer, name),
            }
          owner.set(key, i + 1)
        }
      }
    }
    const fixed = group !== host && item['lora.rank'] != null
    const counts = new Map<number, number>()
    for (const id of ids) {
      const actual = Number(fixed ? rank : ranks[id] || rank)
      counts.set(actual, (counts.get(actual) ?? 0) + 1)
      visitBlock?.(id, names, actual, fixed)
    }
    plan.count += names.length * ids.length
    for (const [actual, count] of counts) {
      plan.parameters += estimateLoRA(count, names, actual, layout)
      if (visit) for (const name of names) visit(count, actual, layout.sizes[name])
    }
    if (p['lora.dora'])
      plan.parameters += ids.length * names.reduce((n, name) => n + layout.sizes[name][1], 0)
  }
  return plan
}

// Component profiles provide projection dimensions for the offline estimate.
// Both halves of a LoRA can have a different quantization threshold outcome.
function compressedBuffers(w: Workflow, host: Block, snapshot: Snapshot) {
  const dora = effective(w, host)['lora.dora']
  let quantized = 0,
    muon = 0,
    factored = 0
  const plan = layerPlan(w, host, snapshot, (count, rank, dimensions) => {
    for (const [height, width] of [
      ...dimensions.map((width) => [rank, width]),
      ...(dora ? [[1, dimensions[1]]] : []),
    ]) {
      const n = height * width
      quantized += count * (n < 4096 ? n * 4 : n + 4 * Math.ceil(n / 256))
      muon += count * (n + 4 * Math.ceil(n / 32))
      factored += count * (width + height + 1) * 4
    }
  })
  if (!plan || plan.conflict) return
  return { adamw8bit: quantized * 2, lion8bit: quantized, adafactor: factored, muon }
}

export function stateSize(w: Workflow, host: Block, parameters: number, snapshot: Snapshot = offline) {
  const { incoming, byId } = branchIndex(w)
  const targets = users(w, host.id)
  if (!targets.length) return
  const totals = new Set<number>()
  const weights = parameters * 4
  let compressed: ReturnType<typeof compressedBuffers>
  for (const train of targets) {
    const edge = incoming.get(train.id)?.find((e) => e.port === 'optimizer')
    const optimizer = edge && byId.get(edge.source)
    const update = optimizer && effective(w, optimizer)
    const kind =
      update?.['training.optimizer'] ??
      branchCatalog(w, train, snapshot).fields['training.optimizer']?.default
    let buffers: number
    if (
      kind === 'adamw8bit' ||
      kind === 'lion8bit' ||
      kind === 'adafactor' ||
      (kind === 'muon' && update?.['training.muon_momentum_precision'] === 'int8')
    ) {
      compressed ??= compressedBuffers(w, host, snapshot)
      if (!compressed) return
      buffers = compressed[kind]
    } else if (kind === 'prodigy') buffers = weights * 4
    else if (kind === 'adamw') buffers = weights * 2
    else if (kind === 'lion' || kind === 'muon') buffers = weights
    else return
    const options = effective(w, train)
    const withEMA =
      options['training.ema_device'] === 'device' && Number(options['training.ema_window']) > 0
    // FP32 parameters + gradients + optimizer buffers + device-resident EMA.
    totals.add(weights * (2 + Number(withEMA)) + buffers)
  }
  return [...totals].sort((a, b) => a - b).map((n) => n / 2 ** 20)
}

export function parentAdapters(w: Workflow, n: Block) {
  const { byId, outgoing } = branchIndex(w)
  const owners = new Set<Block>()
  const addParents = (child: Block, port: string) => {
    for (const e of outgoing.get(child.id) ?? []) {
      const dest = byId.get(e.target)
      if (e.port !== port || !dest) continue
      if (dest.kind === 'new_lora') owners.add(dest)
      else if (port === 'layers' && dest.kind === 'layer_group') addParents(dest, 'group')
    }
  }
  if (n.kind === 'layer_group') addParents(n, 'group')
  if (n.kind === 'layers') addParents(n, 'layers')
  return [...owners]
}
