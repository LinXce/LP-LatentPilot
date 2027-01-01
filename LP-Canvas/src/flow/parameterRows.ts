import { tx } from '../i18n/core.ts'
import { projectionPairs } from './methods.ts'
import { algorithmField, algorithmView, doraKey, magnitudeKey } from './adapterMode'
import { adapterKey } from './catalog'
import { canFollowPolicy, mayPlanBF16 } from './acceleration'
import {
  autoCheckpointKey,
  checkpointKey,
  automaticByDefault,
  checkpointDefault,
  hasCheckpointMode,
} from './checkpointMode'
import { operatorFilter } from './operatorContext'
import { promptList } from './promptRows'
import { resetOverride, staged, modelChain } from './graph'
import { durationKeys, isDuration } from './duration'
import { sliderKeys } from './slider'
import { users } from './branches'
import { fallback, inherits } from './groupValues'
import { computeConflicts, muonPrecisionKeys, placementKeys } from './conditional'
import { enabled, fieldsFor, shortKey } from './fields'
import { activeUnit, unitSearch } from './parameterUnits'
import { intervalFor, intervalState, intervalKeys, intervalVisible, type IntervalState } from './intervals'
import { requiredParameter, editorDefault } from './parameterInfo'
import { acceptsField, effective, parts } from './modules'
import { grouped, groupScope, providers, providedKeys } from './valueLinks'
import { budgetKey } from './vramPresets'
import { matchesMuonMomentum, matchesOptimizer, matchesVramTier } from './nodeSearch'
import { dataSearchTerm } from './dataNames'
import { quick, label, rawLabel } from './labels'
import { doc } from './editor'
import { specs, snapshot } from '../client'
import type { Block, Catalog, Field, Params, Spec } from './types'

export { parameterSlot } from './parameterUnits'

function hasEmaSource(n: Block) {
  const w = doc.value
  const targets = users(w, n.id)
  return (
    !targets.length ||
    targets.some((task) => Number(effective(w, task, specs.value)['training.ema_window'] ?? 0) > 0)
  )
}

function hasDoRA(n: Block) {
  const w = doc.value
  const tasks = users(w, n.id)
  return (
    !tasks.length ||
    tasks.some((t) => {
      const host = modelChain(w, t.id).adapter
      return host && effective(w, host, specs.value)['lora.dora']
    })
  )
}

// Keep card priorities and the common section in sync when the user switches modes.
export function primaryKeys(n: Block, values: Params, interval?: IntervalState) {
  if (n.kind === 'value') return Object.keys(n.params)
  if (n.kind === 'slider') return sliderKeys(values)
  let keys = quick[n.kind] ?? []
  if ((n.kind === 'adapter' || n.kind === 'new_lora') && !values[doraKey])
    keys = keys.filter((key) => key !== magnitudeKey)
  if (staged(doc.value, n)) keys = keys.filter((key) => !isDuration(key))
  if (n.kind === 'output' && hasEmaSource(n))
    keys = [...keys.slice(0, 3), 'output.export_ema', 'output.precision']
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
    const role =
      values['data.regularization'] && values['data.regularization'] !== 'off'
        ? 'data.regularization'
        : values['data.mask_directory']
          ? 'data.mask_directory'
          : undefined
    keys = [
      'data.directory',
      ...(role ? [role, extra] : []),
      'data.caption_format',
      ...(values['data.caption_format'] === 'fixed' ? ['data.fixed_caption'] : []),
      ...(values['data.mask_directory'] ? ['data.mask_directory'] : []),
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
  if (interval) keys = intervalKeys(interval, keys)
  if (['lora_kernel', 'muon_kernel', 'ffn_kernel'].includes(n.kind))
    keys = keys.filter(operatorFilter(doc.value, n, fieldsFor(n)))
  return [...new Set(keys.map((key) => shortKey(n, activeUnit(key, values))))]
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
    ...(staged(w, n) ? durationKeys : []),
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
  const fields = fieldsFor(n)
  const interval = intervalState(n, fields, bound)
  const common = primaryKeys(n, values, interval)
  const planned = mayPlanBF16(w, n, values)
  const relevant = operatorFilter(w, n, fields)
  const prompts = n.kind === 'sample' ? promptList(values['sample.prompts']) : []
  const inheritedSize = prompts.length
    ? prompts.some((item) => typeof item === 'string')
    : !bound.has('sample.prompts')
  const rows = ownedEntries(n, spec)
    .filter(
      ([key]) =>
        (n.kind !== 'value' || Object.hasOwn(n.params, key)) &&
        !(n.kind === 'adapter' && key === doraKey && fields[adapterKey]) &&
        (n.kind !== 'runtime' || key !== autoCheckpointKey) &&
        (key !== 'runtime.adaptive_cache_policy' ||
          n.kind !== 'runtime' ||
          (values['runtime.adaptive_cache'] ?? canFollowPolicy(n, 'runtime.adaptive_cache', w))) &&
        !bound.has(key) &&
        (relevant(key) || Object.hasOwn(n.params, key)) &&
        intervalVisible(interval, key) &&
        (inheritedSize || !['sample.width', 'sample.height'].includes(key)) &&
        (n.kind === 'value' || activeUnit(key, values) === key) &&
        !(key === 'data.bucket_step' && values['data.buckets'] === false) &&
        !(n.kind === 'subset' && values['data.validation_only'] && key === 'data.repeats') &&
        !(values['runtime.low_vram'] && placementKeys.includes(key)),
    )
    .map(([key, field]) => {
      const algorithm = algorithmField(n, key)
        ? algorithmView(w, n, field, values, snapshot.value)
        : undefined
      const f = algorithm?.f ?? field
      const inherited = inherits(n, key)
      const position = common.indexOf(key)
      const needsEma = key === 'sample.use_ema' || (key === 'output.export_ema' && n.kind === 'output')
      const available =
        (!needsEma || hasEmaSource(n)) &&
        (key !== 'output.dora_format' || n.kind !== 'output' || hasDoRA(n))
      const preset = resetOverride(key)
      const checkpoint = hasCheckpointMode(n, key, fields)
      const value =
        algorithm?.value ??
        (key === 'output.export_ema' && !available
          ? false
          : (n.params[key] ?? (inherited ? '' : checkpointDefault(n, key, f.default))))
      return {
        key,
        f,
        interval: interval?.primary === key ? interval : undefined,
        secondInterval: interval?.mode === 'both' && key === interval.epochs ? interval : undefined,
        resetValue:
          checkpoint && automaticByDefault(n)
            ? tx('自动')
            : (preset ?? checkpointDefault(n, key, editorDefault(key, f))),
        required: requiredParameter(n.kind, key, f, values),
        followsTarget: false,
        modified: algorithm
          ? algorithm.value !== 'lora'
          : checkpoint
            ? Object.hasOwn(n.params, checkpointKey) || Object.hasOwn(n.params, autoCheckpointKey)
            : preset === undefined
              ? Object.hasOwn(n.params, key)
              : value !== preset,
        value,
        placeholder: inherited ? fallback(w, n, key, snapshot.value) : undefined,
        allowed: (n.kind === 'value' || enabled(key, values, n.kind, fields, planned)) && available,
        order: n.kind === 'value' ? 0 : position < 0 ? 99 : position,
      }
    })
    // Keep imported conflicts visible so they can be reset. Do not add
    // disabled optimizer-specific settings to unrelated drafts.
    .filter(
      (row) =>
        row.allowed ||
        row.modified ||
        !(
          row.key.startsWith('data.slider_') ||
          [
            'data.mask_invert',
            'data.mask_floor',
            'data.regularization',
            'data.alpha_mask',
            'data.mask_directory',
          ].includes(row.key) ||
          row.key.startsWith('training.prodigy_') ||
          row.key === 'training.adafactor_clip_threshold' ||
          row.key === 'training.adamw_update' ||
          muonPrecisionKeys.includes(row.key)
        ),
    )
    .sort(
      (a, b) => a.order - b.order || (n.kind === 'optimizer' ? Number(b.allowed) - Number(a.allowed) : 0),
    )
  // Requiredness changes with the selected target. Keep the selector and
  // its dependent control together, even when the targets are in Details.
  for (const [parentKey, childKey] of [
    ...projectionPairs,
    ['runtime.adaptive_cache', 'runtime.adaptive_cache_policy'],
    ['data.buckets', 'data.bucket_step'],
  ]) {
    const child = rows.findIndex((r) => r.key === childKey)
    if (child < 0) continue
    const parent = rows.find((r) => r.key === parentKey)
    if (!parent) continue
    const [dependent] = rows.splice(child, 1)
    dependent.order = parent.order
    dependent.followsTarget = true
    rows.splice(rows.indexOf(parent) + 1, 0, dependent)
  }
  return rows
}
export type ParameterRow = ReturnType<typeof parameterRows>[number]

// Native validation reports the raw key, including the inactive side of a
// unit switch. Find the control actually on screen without changing its value.
export function visibleParameter(n: Block, key: string) {
  const rows = parameterRows(n)
  if (rows.some((r) => r.key === key)) return key
  if (n.kind === 'adapter' && key === doraKey) return adapterKey
  if (key === autoCheckpointKey && rows.some((r) => r.key === checkpointKey)) return checkpointKey
  const pair = intervalFor(key)
  if (pair) return rows.find((r) => r.interval?.steps === pair.steps)?.key ?? key
  return activeUnit(key, effective(doc.value, n, specs.value))
}

export function changedParameter(row: ParameterRow) {
  if (!row.modified) return false
  if (row.key === 'training.max_epochs' || row.key === 'data.megapixels' || row.key === 'data.resolutions')
    return true
  const a = row.value,
    b = row.resetValue
  return Array.isArray(a) && Array.isArray(b)
    ? a.length !== b.length || a.some((v, i) => v !== b[i])
    : a !== b
}

export function optionalParameter(row: ParameterRow) {
  return row.order === 99 && (!row.required || row.followsTarget)
}

// Keep both halves of a compound control reachable when filtering. A custom
// projection cannot be enabled without its target selector and vice versa.
function filterRows(rows: ParameterRow[], test: (row: ParameterRow) => boolean) {
  const found = new Set(rows.filter(test))
  const interval = rows.some((row) => (row.interval || row.secondInterval) && found.has(row))
  for (const [i, row] of rows.entries()) {
    if (!row.followsTarget) continue
    const parent = rows[i - 1]
    if (parent && (found.has(parent) || found.has(row))) {
      found.add(parent)
      found.add(row)
    }
  }
  return rows.filter((row) => (interval && (row.interval || row.secondInterval)) || found.has(row))
}
export function modifiedRows(rows: ParameterRow[]) {
  return filterRows(rows, (row) => row.modified)
}

export function matchingRows(rows: ParameterRow[], query: string) {
  const search = dataSearchTerm(query.toLowerCase().trim())
  if (!search) return rows
  return filterRows(
    rows,
    ({ key, f, interval }) =>
      (interval &&
        [
          interval.title,
          label(interval.steps),
          label(interval.epochs),
          interval.steps,
          interval.epochs,
          tx('步数 轮次 同时'),
        ]
          .join(' ')
          .toLowerCase()
          .includes(search)) ||
      (key === 'training.optimizer' && matchesOptimizer(search, f.choices)) ||
      ((key === adapterKey || key === doraKey) &&
        [doraKey, 'LoRA+', ...f.choices].some((v) => String(v).toLowerCase().includes(search))) ||
      (key === 'training.muon_momentum_precision' && matchesMuonMomentum(search)) ||
      (key === budgetKey && matchesVramTier(search)) ||
      (key === 'data.validation_only' &&
        tx('数据集用途 参与训练 仅用于验证').toLowerCase().includes(search)) ||
      (key === 'data.validation_split' &&
        tx('验证集来源 验证集比例 按比例 独立目录').toLowerCase().includes(search)) ||
      unitSearch(key, search) ||
      [key, rawLabel(key), f.editorLabel ?? label(key), f.detail, tx(f.detail)]
        .join(' ')
        .toLowerCase()
        .includes(search),
  )
}
