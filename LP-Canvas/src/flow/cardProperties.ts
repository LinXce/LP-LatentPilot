import { tx } from '../i18n/core.ts'
import { algorithmField, algorithmView, plusKey } from './adapterMode'
import { doc } from './editor'
import { checkpointDefault } from './checkpointMode'
import { fieldsFor, enabled } from './fields'
import { effective } from './modules'
import { fieldOwner } from './preparation'
import { grouped, groupScope, providers } from './valueLinks'
import { hasInterval, intervalState, type IntervalState } from './intervals'
import { fallback, inherits } from './groupValues'
import { isRateTable, rateText } from './blockRates'
import { parameterRows, primaryKeys, changedParameter } from './parameterRows'
import { rowLimit } from './dimensions'
import { display } from './labels'
import { ranges } from './layers'
import { validPrompt } from './promptRows'
import { specs, snapshot } from '../client'
import { resolved } from './resources'
import { datasetName } from '../library/datasetNames'
import type { Block, Field, Value } from './types'

export function item(
  owner: Block,
  key: string,
  field: Field,
  value: Value,
  placeholder?: string,
  interval?: IntervalState,
) {
  let summary: string | undefined, hint: string | undefined
  if (field.path) {
    if (typeof value === 'string' && value) {
      hint = resolved(value)
      summary =
        (key === 'data.directory' && datasetName(value, owner.dataset_id)) ||
        hint.split(/[/\\]/).filter(Boolean).at(-1)
    } else if (specs.value[owner.kind].module?.host === 'model') summary = tx('自动查找')
  } else if (key === 'lora.block_ranks' && Array.isArray(value)) {
    const count = value.filter(Boolean).length
    summary = count ? tx('{0} 层已指定', count) : tx('按预算分配')
    hint = tx(field.detail)
  } else if (isRateTable(key) && Array.isArray(value)) {
    summary = value.length ? tx('{0} 个区间', value.length) : tx('全部 × 1')
    hint = rateText(value) || tx(field.detail)
  } else if (key === 'data.edits' && Array.isArray(value)) {
    summary = value.length ? tx('{0} 项', value.length) : tx('未调整')
    hint = tx(field.detail)
  } else if (Array.isArray(value)) {
    if (key.endsWith('.blocks')) summary = ranges(value as number[]) || tx('全部层')
    else if (key === 'runtime.lora_int8_projections' && !value.length) summary = tx('全部训练投影')
    else summary = display(value)
    hint =
      value
        .map((row) => (validPrompt(row) ? row.width + ' × ' + row.height + ' · ' + row.prompt : row))
        .join(key === 'sample.prompts' ? '\n' : ' · ')
        .slice(0, 500) || tx(field.detail)
  }
  return { owner, key, field, value, placeholder, summary, hint, interval }
}

// Only common fields may mirror a linked provider. The remaining rows belong
// to the card itself and use the same filters as the inspector.
function commonRows(n: Block) {
  const w = doc.value,
    catalog = specs.value
  if (catalog[n.kind]?.version !== n.version) return []
  const values = effective(w, n, catalog)
  const interval = hasInterval(n) ? intervalState(n, fieldsFor(n), providers(w, n)) : undefined
  const keys = primaryKeys(n, values, interval)
  const restricted = grouped(w, n)
  const paired = keys.includes(plusKey) && !!fieldsFor(n)[plusKey]
  const grid =
    ['dataset', 'buckets'].includes(n.kind) &&
    values['data.buckets'] !== false &&
    fieldsFor(n)['data.bucket_step']
  return keys
    .flatMap((key) => {
      const owner = fieldOwner(w, n, key, catalog)
      if (restricted && groupScope.includes(key)) return []
      const fields = fieldsFor(owner)
      const field = fields[key]
      if (!field || catalog[owner.kind]?.version !== owner.version) return []
      if (
        owner.kind !== 'value' &&
        !enabled(key, owner === n ? values : effective(w, owner, catalog), owner.kind, fields)
      )
        return []
      if (algorithmField(owner, key)) {
        const { f, value } = algorithmView(w, owner, field, values, snapshot.value)
        return [item(owner, key, f, value)]
      }
      const inherited = inherits(owner, key)
      const value = owner.params[key] ?? (inherited ? '' : checkpointDefault(owner, key, field.default))
      const placeholder = inherited ? fallback(w, owner, key, snapshot.value) : undefined
      return [item(owner, key, field, value, placeholder, interval?.primary === key ? interval : undefined)]
    })
    .filter((row) => n.kind !== 'runtime' || !catalog.runtime?.strategies || row.key !== 'runtime.device')
    .slice(
      0,
      paired ? 4 : grid ? 3 : rowLimit(n) - (n.kind === 'runtime' && catalog.runtime?.strategies ? 1 : 0),
    )
}

export function cardSettings(n: Block) {
  const common = commonRows(n)
  const keys = new Set(common.map((row) => row.key))
  const extra = parameterRows(n).filter((row) => row.allowed && !keys.has(row.key))
  return { common, extra, changed: extra.filter(changedParameter).length }
}

export function detailRows(n: Block, fields: ReturnType<typeof cardSettings>['extra']) {
  return fields.map((row) => item(n, row.key, row.f, row.value, row.placeholder, row.interval))
}
