import { operatorKeys, placementKeys, reconcileFields, swapRates, updateMode } from './conditional.ts'
import { adapterIds } from './methods.ts'
import { isRateTable, rateIssue } from './blockRates.ts'
import { mayPlanBF16 } from './acceleration.ts'
import { operatorAdapter, operatorScopes } from './operatorContext.ts'
import { providers } from './valueLinks.ts'
import { branchIndex, users } from './branches.ts'
import { adapterKey, before, modelChain, modelKey, offline, selection } from './graph.ts'
import type { Block, Catalog, Params, Workflow } from './types.ts'

// Resolve ownership only on a model change. Shared components must stay intact,
// including a layer picker connected to an adapter without a training target.
function owners(w: Workflow) {
  // A sampler is drawn downstream of its task, but its schedule belongs to that task's model.
  const { parents } = branchIndex(w)
  const result = new Map<string, Set<string>>()
  for (const n of w.nodes) {
    if (!['model', 'new_lora', 'adapter', 'train', 'train_stage', 'statistics'].includes(n.kind)) continue
    const parent = ['train', 'train_stage'].includes(n.kind) ? modelChain(w, n.id).adapter : n
    const model = n.kind === 'model' ? n : before(w, parent?.id ?? '', 'base')
    if (!model) continue
    const todo = [n.id]
    while (todo.length) {
      const id = todo.pop()!
      const set = result.get(id) ?? new Set<string>()
      if (set.has(model.id)) continue
      set.add(model.id)
      result.set(id, set)
      for (const e of parents.get(id) ?? []) todo.push(e.source)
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
  // Keep MOSS experiments in the owning model draft, including settings on
  // split nodes and disabled Clean-end controls.
  ...Object.keys(offline.catalogs['moss_image_base/lora'].fields).filter(
    (key) => key.startsWith('training.moss_') || key.startsWith('runtime.moss_'),
  ),
  'runtime.async_activation_offload',
  'runtime.weight_prefetch',
  'training.muon_update',
  'training.adamw_update',
  'runtime.base_storage',
  'runtime.low_vram',
  ...placementKeys,
  'sample.skip_layer',
  'sample.steps',
  'sample.guidance',
  'sample.shift',
  'training.learning_rate',
  'training.schedule',
  'training.min_lr_ratio',
  'training.lr_cycles',
  'training.lr_power',
  'training.hold_steps',
  'training.timestep',
  'training.time_shift',
  'training.sigma_mu',
  'training.sigma_std',
  'training.sigma_cutoff',
  'training.uniform_mix',
  'lora.mod_rank',
  'lora.mod_alpha',
  'lora.block_ranks',
  'boft.block_size',
  'boft.stages',
  ...adapterIds.flatMap((id) => ['blocks', 'targets', 'projections', 'block_lr'].map((k) => id + '.' + k)),
])

function migrate(params: Params, base: string, from: string) {
  const layout = offline.capabilities.components.base_models?.find((m) => m.id === base)?.projections
  if (!layout) return {}
  const fields: Catalog['fields'] = Object.assign(
    {},
    ...adapterIds.map((id) => offline.catalogs[base + '/' + id]?.fields),
  )
  const next: Params = {}
  for (const [k, v] of Object.entries(params)) {
    // Do not carry an out-of-range multiplier into a shorter model. Its full
    // table remains in the original base's draft.
    if (isRateTable(k) && rateIssue(v, layout.depth)) continue
    if (k === 'lora.block_ranks') {
      // Rank plans are costed against the owning model's actual projection
      // dimensions. Preserve the old draft even if the depths happen to match.
      const previous = offline.capabilities.components.base_models?.find((m) => m.id === from)?.projections
      if (
        previous?.depth !== layout.depth ||
        JSON.stringify(previous.sizes) !== JSON.stringify(layout.sizes)
      )
        continue
    }
    const field = fields[k]
    if (
      paths.has(k) ||
      ((k.startsWith('runtime.ffn_') || k.startsWith('runtime.lokr_')) &&
        !base.startsWith('moss_image_')) ||
      (k === 'runtime.norm_rope' && base === 'krea2') ||
      !field ||
      (typeof v === 'number' &&
        ((field.maximum !== null && v > field.maximum) || (field.minimum !== null && v < field.minimum)))
    )
      continue
    if (field.choices.length && !field.choices.includes(v as string)) continue
    next[k] = v
  }
  if (params['training.schedule'] === 'dual_cosine' && !next['training.schedule'])
    delete next['training.hold_steps']
  for (const method of adapterIds) {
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
    const restored = drafts[prefix + to] ?? migrate(scoped, to, from)
    const result = Object.fromEntries(Object.entries(params).filter(([k]) => !specific.has(k)))
    for (const [k, v] of Object.entries(restored)) if (specific.has(k)) result[k] = v
    return result
  }
  const method = n.kind === 'adapter' ? String(n.params[adapterKey] ?? 'lora') : ''
  // Model-specific drafts always store ordinary rates in the active slot,
  // even if the user changed models while editing a Prodigy multiplier.
  const prodigy = n.kind === 'optimizer' && n.params['training.optimizer'] === 'prodigy'
  const active = prodigy ? { ...n.params } : n.params
  const parked = prodigy ? { ...n.inactive } : n.inactive
  if (prodigy) swapRates(active, parked!)
  const params = update(active, method)
  if (n.kind === 'model') params[modelKey] = to
  const hidden = 'hidden_' + method
  const inactive = parked || hidden + to in drafts ? update(parked ?? {}, hidden) : undefined
  if (prodigy) swapRates(params, inactive!)
  for (const other of adapterIds) {
    if (!method || other === method) continue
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
    if (!['optimizer', 'muon_kernel'].includes(n.kind)) return updated
    const owner = n.kind === 'optimizer' ? n : optimizerOwner(w, n)
    if (!owner || key in owner.params || providers(w, owner).has(key)) return updated
    // An implicit optimizer follows its base. Apply the same conditional field
    // rules as a manual change without turning the new default into an override.
    const method = selection(w, n)[1]
    const fields = (base: string) => {
      const id = base + '/' + method
      return (snapshot.catalogs[id] ?? offline.catalogs[id])?.fields
    }
    const defaults = fields(next)
    if (!defaults || fields(current)?.[key]?.default === defaults[key]?.default) return updated
    const mode = updateMode(updated.params, updated.inactive, key, undefined, 'optimizer', defaults)
    return { ...updated, ...mode, inactive: Object.keys(mode.inactive).length ? mode.inactive : undefined }
  })
}

export function changeMethod(n: Block, next: string) {
  const current = String(n.params[adapterKey] ?? 'lora')
  const drafts = { ...n.drafts, [current]: n.params, ['hidden_' + current]: n.inactive ?? {} }
  return { params: { ...drafts[next], [adapterKey]: next }, inactive: drafts['hidden_' + next], drafts }
}

function optimizerOwner(w: Workflow, n: Block) {
  const { outgoing, byId } = branchIndex(w)
  const edges = outgoing.get(n.id)
  if (edges?.length === 1 && edges[0].port === 'muon_kernel') return byId.get(edges[0].target)
}

export function updateOptimizerPart(w: Workflow, owner: Block, next: Params, fields: Catalog['fields']) {
  const child = before(w, owner.id, 'muon_kernel')
  if (!child || optimizerOwner(w, child)?.id !== owner.id) return
  const key = 'training.optimizer'
  const { params, inactive } = updateMode(child.params, child.inactive, key, next[key], 'optimizer', fields)
  delete params[key]
  return { ...child, params, inactive: Object.keys(inactive).length ? inactive : undefined }
}

// A change on one branch must never rewrite an operator used by another.
// Preserve both the selected and the already parked values of the old method.
export function changeAdapter(w: Workflow, adapter: Block, next: string) {
  const from = String(adapter.params[adapterKey] ?? 'lora')
  const tasks = new Set(users(w, adapter.id))
  if (from === next) return w.nodes
  return w.nodes.map((n) => {
    if (n === adapter || n.id === adapter.id) return { ...n, ...changeMethod(n, next) }
    if (n.kind === 'train_stage' && modelChain(w, n.id).adapter?.id === adapter.id) {
      const remap = (params: Params) =>
        Object.fromEntries(
          Object.entries(params).map(([k, v]) => [
            k.startsWith(from + '.') ? next + k.slice(from.length) : k,
            v,
          ]),
        )
      const drafts =
        n.drafts &&
        Object.fromEntries(Object.entries(n.drafts).map(([key, params]) => [key, remap(params)]))
      return { ...n, params: remap(n.params), inactive: n.inactive && remap(n.inactive), drafts }
    }
    if (!['runtime', 'precision', 'kernels', 'lora_kernel', 'int8_kernel', 'ffn_kernel'].includes(n.kind))
      return n
    const receivers = users(w, n.id)
    if (!receivers.length || !receivers.every((t) => tasks.has(t))) return n
    const drafts = { ...n.drafts }
    let changed = false
    // LoRA and LoKr share projection options. Keep them on either branch
    // and park them only when leaving both supported methods.
    const oldScopes = operatorScopes(from)
    const newScopes = operatorScopes(next)
    function swap(values: Params, prefix: string) {
      const result = { ...values }
      for (const scope of oldScopes) {
        if (newScopes.includes(scope)) continue
        const parked = Object.entries(values).filter(([k]) => operatorAdapter(k) === scope)
        if (!parked.length) continue
        changed = true
        drafts[prefix + scope] = Object.fromEntries(parked)
        for (const [key] of parked) delete result[key]
      }
      for (const scope of newScopes) {
        if (oldScopes.includes(scope) || !drafts[prefix + scope]) continue
        changed = true
        for (const [k, value] of Object.entries(drafts[prefix + scope]))
          if (operatorAdapter(k) === scope && !(k in result)) result[k] = value
        delete drafts[prefix + scope]
      }
      return result
    }
    const [base] = selection(w, n)
    // Model profiles can be restored after a later method change. Rotate their
    // parked fields too, so they never reintroduce the other adapter's knobs.
    for (const { id } of offline.capabilities.components.base_models ?? []) {
      if (id === base) continue
      for (const prefix of ['', 'hidden_']) {
        const name = prefix + id
        if (drafts[name]) drafts[name] = swap(drafts[name], 'operator_' + name + '_')
      }
    }
    const params = { ...swap(n.params, 'operator_' + base + '_') }
    const inactive = { ...swap(n.inactive ?? {}, 'operator_hidden_' + base + '_') }
    if (!changed) return n
    // Precision or fusion policy can change while the other adapter is active.
    const keys = operatorKeys.filter((key) => newScopes.includes(operatorAdapter(key) ?? ''))
    reconcileFields(params, inactive, keys, n.kind, undefined, mayPlanBF16(w, n, params))
    return { ...n, params, inactive: Object.keys(inactive).length ? inactive : undefined, drafts }
  })
}
