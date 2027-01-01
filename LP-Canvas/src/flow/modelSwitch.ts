import { operatorKeys, placementKeys, updateMode } from './conditional.ts'
import { providers } from './valueLinks.ts'
import { branchIndex } from './branches.ts'
import { adapterKey, before, modelKey, offline, selection } from './graph.ts'
import type { Block, Params, Workflow } from './types.ts'

// Resolve ownership only on a model change. Shared components must stay intact,
// including a layer picker connected to an adapter without a training target.
function owners(w: Workflow) {
  const { incoming } = branchIndex(w)
  const result = new Map<string, Set<string>>()
  for (const n of w.nodes) {
    if (!['model', 'new_lora', 'adapter', 'train', 'statistics'].includes(n.kind)) continue
    const parent = n.kind === 'train' ? before(w, n.id, 'adapted') : n
    const model = n.kind === 'model' ? n : before(w, parent?.id ?? '', 'base')
    if (!model) continue
    const todo = [n.id]
    while (todo.length) {
      const id = todo.pop()!
      const set = result.get(id) ?? new Set<string>()
      if (set.has(model.id)) continue
      set.add(model.id)
      result.set(id, set)
      for (const e of incoming.get(id) ?? []) todo.push(e.source)
    }
  }
  return result
}

export const modelPaths = [
  'model.root',
  'model.transformer',
  'model.text_encoder',
  'model.tokenizer',
  'model.vae',
  'model.search_dirs',
]
const paths = new Set([...modelPaths, 'lora.channel_mean', 'lora.channel_stats'])
const specific = new Set([
  ...paths,
  modelKey,
  'runtime.compute_mode',
  'runtime.kernel_mode',
  ...operatorKeys,
  'runtime.weight_prefetch',
  'training.muon_update',
  'runtime.base_storage',
  'runtime.low_vram',
  ...placementKeys,
  'sample.skip_layer',
  'sample.steps',
  'sample.guidance',
  'sample.shift',
  'training.learning_rate',
  'training.timestep',
  'training.time_shift',
  'training.sigma_mu',
  'training.sigma_std',
  'training.sigma_cutoff',
  'training.uniform_mix',
  'lora.mod_rank',
  'lora.mod_alpha',
  'lora.blocks',
  'lora.targets',
  'lora.projections',
  'lokr.blocks',
  'lokr.targets',
  'lokr.projections',
])

function migrate(params: Params, base: string) {
  const layout = offline.capabilities.components.base_models?.find((m) => m.id === base)?.projections
  if (!layout) return {}
  const fields = {
    ...offline.catalogs[base + '/lora']?.fields,
    ...offline.catalogs[base + '/lokr']?.fields,
  }
  const next: Params = {}
  for (const [k, v] of Object.entries(params)) {
    const field = fields[k]
    if (
      paths.has(k) ||
      (k.startsWith('runtime.ffn_') && !base.startsWith('moss_image_')) ||
      !field ||
      (typeof v === 'number' &&
        ((field.maximum !== null && v > field.maximum) || (field.minimum !== null && v < field.minimum)))
    )
      continue
    if (field.choices.length && !field.choices.includes(v as string)) continue
    next[k] = v
  }
  for (const method of ['lora', 'lokr']) {
    const [target, blocks, projections] = ['targets', 'blocks', 'projections'].map((k) => method + '.' + k)
    const ids = params[blocks]
    const chosen = params[projections]
    // Empty blocks mean every block. Never expand an incompatible selection silently.
    if (
      (Array.isArray(ids) && ids.some((b) => Number(b) >= layout.depth)) ||
      (params[target] !== undefined && next[target] === undefined) ||
      (Array.isArray(chosen) && chosen.some((k) => !layout.targets.all.includes(String(k))))
    ) {
      next[target] = 'custom'
      delete next[projections]
      delete next[blocks]
    }
  }
  return next
}

function profile(n: Block, from: string, to: string): Block {
  const drafts = { ...n.drafts }
  const update = (params: Params, prefix: string) => {
    const scoped = Object.fromEntries(Object.entries(params).filter(([k]) => specific.has(k)))
    if (n.kind !== 'model' && !Object.keys(scoped).length && !(prefix + to in drafts)) return params
    drafts[prefix + from] = scoped
    const restored = drafts[prefix + to] ?? migrate(scoped, to)
    const result = Object.fromEntries(Object.entries(params).filter(([k]) => !specific.has(k)))
    for (const [k, v] of Object.entries(restored)) if (specific.has(k)) result[k] = v
    return result
  }
  const method = n.kind === 'adapter' ? String(n.params[adapterKey] ?? 'lora') : ''
  const params = update(n.params, method)
  if (n.kind === 'model') params[modelKey] = to
  const hidden = 'hidden_' + method
  const inactive = n.inactive || hidden + to in drafts ? update(n.inactive ?? {}, hidden) : undefined
  if (method) {
    const other = method === 'lora' ? 'lokr' : 'lora'
    if (drafts[other]) drafts[other] = update(drafts[other], other)
    if (drafts['hidden_' + other])
      drafts['hidden_' + other] = update(drafts['hidden_' + other], 'hidden_' + other)
  }
  if (params === n.params && inactive === n.inactive && !method) return n
  return { ...n, params, inactive, drafts }
}

export function changeModel(w: Workflow, model: Block, next: string, snapshot = offline) {
  const current = String(model.params[modelKey] ?? 'moss_image_base')
  if (current === next) return w.nodes
  const refs = owners(w)
  return w.nodes.map((n) => {
    const uses = refs.get(n.id)
    if (
      n.kind === 'value' ||
      !uses?.has(model.id) ||
      uses.size > 1 ||
      offline.capabilities.nodes[n.kind]?.version !== n.version
    )
      return n
    const updated = profile(n, current, next)
    const key = 'training.optimizer'
    if (n.kind !== 'optimizer' || key in n.params || providers(w, n).has(key)) return updated
    // An implicit optimizer follows its base. Apply the same conditional field
    // rules as a manual change without turning the new default into an override.
    const method = selection(w, n)[1]
    const fields = (base: string) => {
      const id = base + '/' + method
      return (snapshot.catalogs[id] ?? offline.catalogs[id])?.fields
    }
    const defaults = fields(next)
    if (!defaults || fields(current)?.[key]?.default === defaults[key]?.default) return updated
    const mode = updateMode(updated.params, updated.inactive, key, undefined, n.kind, defaults)
    return { ...updated, ...mode, inactive: Object.keys(mode.inactive).length ? mode.inactive : undefined }
  })
}

export function changeMethod(n: Block, next: string) {
  const current = String(n.params[adapterKey] ?? 'lora')
  const drafts = { ...n.drafts, [current]: n.params, ['hidden_' + current]: n.inactive ?? {} }
  return { params: { ...drafts[next], [adapterKey]: next }, inactive: drafts['hidden_' + next], drafts }
}
