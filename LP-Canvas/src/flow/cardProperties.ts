import { doc } from './editor'
import { fieldsFor, enabled } from './fields'
import { effective } from './modules'
import { fieldOwner } from './preparation'
import { grouped, groupScope } from './valueLinks'
import { fallback, inheritedKeys } from './groupValues'
import { isSize, sizeKey } from './size'
import { parameterRows, primaryKeys, changedParameter } from './parameterRows'
import { rowLimit } from './dimensions'
import { display } from './labels'
import { ranges } from './layers'
import { specs, snapshot } from '../client'
import { resolved } from './resources'
import type { Block, Field, Value } from './types'

function item(owner: Block, key: string, field: Field, value: Value, placeholder?: string) {
  let summary: string | undefined, hint: string | undefined
  if (field.path) {
    if (typeof value === 'string' && value) {
      hint = resolved(value)
      summary = hint.split(/[/\\]/).filter(Boolean).at(-1)
    } else if (specs.value[owner.kind].module?.host === 'model') summary = '自动查找'
  } else if (Array.isArray(value)) {
    summary = key.endsWith('.blocks') ? ranges(value as number[]) || '全部层' : display(value)
    hint = value.join(' · ').slice(0, 500) || field.detail
  }
  return { owner, key, field, value, placeholder, summary, hint }
}

// Only common fields may mirror a linked provider. The remaining rows belong
// to the card itself and use the same filters as the inspector.
function commonRows(n: Block) {
  const w = doc.value,
    catalog = specs.value
  if (catalog[n.kind]?.version !== n.version) return []
  const values = effective(w, n, catalog)
  const keys = primaryKeys(n, values)
  const restricted = grouped(w, n)
  return keys
    .flatMap((key) => {
      const owner = fieldOwner(w, n, key, catalog)
      if (isSize(key)) key = sizeKey(owner.params)
      if (restricted && groupScope.includes(key)) return []
      const field = fieldsFor(owner)[key]
      if (!field || catalog[owner.kind]?.version !== owner.version) return []
      if (
        owner.kind !== 'value' &&
        !enabled(key, owner === n ? values : effective(w, owner, catalog), owner.kind)
      )
        return []
      const inherited = owner.kind === 'layer_group' && inheritedKeys.includes(key)
      const value = owner.params[key] ?? (inherited ? '' : field.default)
      const placeholder = inherited ? fallback(w, owner, key, snapshot.value) : undefined
      return [item(owner, key, field, value, placeholder)]
    })
    .slice(0, rowLimit(n))
}

export function cardSettings(n: Block) {
  const common = commonRows(n)
  const keys = new Set(common.map((row) => row.key))
  const extra = parameterRows(n).filter((row) => row.allowed && !keys.has(row.key))
  return { common, extra, changed: extra.filter(changedParameter).length }
}

export function detailRows(n: Block, fields: ReturnType<typeof cardSettings>['extra']) {
  return fields.map((row) => item(n, row.key, row.f, row.value, row.placeholder))
}
