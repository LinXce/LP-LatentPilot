import { users } from './branches'
import { fallback, inheritedKeys } from './groupValues'
import { computeConflicts, placementKeys } from './conditional'
import { enabled, fieldsFor, shortKey } from './fields'
import { isSize, sizeKey } from './size'
import { durationKey, isDuration } from './duration'
import { acceptsField, effective, parts } from './modules'
import { grouped, groupScope, providers, providedKeys } from './valueLinks'
import { budgetKey } from './vramPresets'
import { matchesVramTier } from './nodeSearch'
import { dataSearchTerm } from './dataNames'
import { quick, label } from './labels'
import { doc } from './editor'
import { specs, snapshot } from '../client'
import type { Block, Catalog, Field, Params, Spec } from './types'

// Keep card priorities and the common section in sync when the user switches modes.
export function primaryKeys(n: Block, values: Params) {
  if (n.kind === 'value') return Object.keys(n.params)
  let keys = quick[n.kind] ?? []
  if (
    n.kind === 'runtime' &&
    !values['runtime.low_vram'] &&
    (snapshot.value.capabilities.features.includes('vram_budget') ||
      Object.hasOwn(n.params, budgetKey) ||
      Number(values[budgetKey]) > 0)
  )
    keys = [...keys.slice(0, 2), budgetKey, ...keys.slice(2)]
  if (n.kind === 'runtime' && (values['runtime.low_vram'] || values['runtime.vae_encode_cpu']))
    keys = [...keys.slice(0, 3), 'runtime.vae_encode_cpu', ...keys.slice(3)]
  if (n.kind === 'subset') {
    const extra = values['data.validation_only'] ? 'data.validation_only' : 'data.repeats'
    keys = [
      'data.directory',
      'data.caption_format',
      ...(values['data.caption_format'] === 'fixed' ? ['data.fixed_caption'] : []),
      extra,
    ]
  }
  if (n.kind === 'caption') {
    const format = values['data.caption_format']
    if (format === 'fixed')
      keys = ['data.caption_format', 'data.fixed_caption', 'data.prefix', 'data.suffix']
    else if (format === 'layout_json') keys = ['data.caption_format', 'data.caption_extension']
    else keys = ['data.caption_format', 'data.prefix', 'data.suffix']
  }
  return [
    ...new Set(
      keys.map((key) => {
        if (isSize(key)) return sizeKey(values)
        if (
          key === 'training.save_every' &&
          Number(values['training.save_every_epochs']) > 0 &&
          values[key] === 0
        )
          return 'training.save_every_epochs'
        if (key === 'training.warmup_steps' && Number(values['training.warmup_ratio']) > 0)
          return 'training.warmup_ratio'
        if (isDuration(key)) return durationKey(values)
        return shortKey(n, key)
      }),
    ),
  ]
}

export function unavailability(n: Block, catalog: Catalog) {
  return computeConflicts(catalog, effective(doc.value, n, specs.value))
}

// Connected modules and shared inputs are edited at the source. The host's
// inactive draft stays intact until the wire is disconnected.
export function boundKeys(n: Block) {
  const w = doc.value
  return new Set([
    ...providedKeys(providers(w, n)),
    ...(grouped(w, n) ? groupScope : []),
    ...parts(w, n, specs.value).flatMap((p) => (p.source ? p.fields : [])),
  ])
}
// Filter the full catalog only once per descriptor and model/adapter pair.
const entries = new WeakMap<Spec, WeakMap<Record<string, Field>, [string, Field][]>>()
function ownedEntries(n: Block, spec: Spec) {
  const fields = fieldsFor(n)
  let cache = entries.get(spec)
  if (!cache) entries.set(spec, (cache = new WeakMap()))
  let fieldsForKind = cache.get(fields)
  if (!fieldsForKind) {
    fieldsForKind = Object.entries(fields).filter(
      ([key, f]) =>
        !['output.directory', 'data.subsets'].includes(key) && acceptsField(n.kind, key, f.owner, spec),
    )
    cache.set(fields, fieldsForKind)
  }
  return fieldsForKind
}
export function parameterRows(n: Block, bound = boundKeys(n)) {
  const w = doc.value,
    spec = specs.value[n.kind]
  if (!spec || spec.version !== n.version) return []
  const values = effective(w, n, specs.value)
  const common = primaryKeys(n, values)
  return ownedEntries(n, spec)
    .filter(
      ([key]) =>
        (n.kind !== 'value' || Object.hasOwn(n.params, key)) &&
        !bound.has(key) &&
        (n.kind === 'value' || !isDuration(key) || key === durationKey(values)) &&
        !(values['runtime.low_vram'] && placementKeys.includes(key)) &&
        (!isSize(key) || key === sizeKey(values)),
    )
    .map(([key, f]) => {
      const inherited = n.kind === 'layer_group' && inheritedKeys.includes(key)
      const position = common.indexOf(key)
      const targets = key === 'sample.use_ema' ? users(w, n.id) : []
      return {
        key,
        f,
        modified: Object.hasOwn(n.params, key),
        value: n.params[key] ?? (inherited ? '' : f.default),
        placeholder: inherited ? fallback(w, n, key, snapshot.value) : undefined,
        allowed:
          (n.kind === 'value' || enabled(key, values, n.kind)) &&
          (!targets.length ||
            targets.some((t) => Number(effective(w, t, specs.value)['training.ema_window'] ?? 0) > 0)),
        order: n.kind === 'value' ? 0 : position < 0 ? 99 : position,
      }
    })
    .sort((a, b) => a.order - b.order)
}
export type ParameterRow = ReturnType<typeof parameterRows>[number]

export function changedParameter(row: ParameterRow) {
  if (!row.modified) return false
  const a = row.value,
    b = row.f.default
  return Array.isArray(a) && Array.isArray(b)
    ? a.length !== b.length || a.some((v, i) => v !== b[i])
    : a !== b
}

export function optionalParameter(row: ParameterRow) {
  return row.order === 99 && !row.f.required && !(row.allowed && row.key.endsWith('.projections'))
}

export function matchingRows(rows: ParameterRow[], query: string) {
  const search = dataSearchTerm(query.toLowerCase().trim())
  if (!search) return rows
  return rows.filter(
    ({ key, f }) =>
      (key === budgetKey && matchesVramTier(search)) ||
      (isDuration(key) &&
        '训练总量 训练目标 总轮次 训练轮次 总更新步数 训练步数 training.max_epochs training.max_steps'.includes(
          search,
        )) ||
      (isSize(key) && '分辨率 mp 像素上限 data.resolution data.megapixels'.includes(search)) ||
      (key + label(key) + f.detail).toLowerCase().includes(search),
  )
}
