import { doc } from './editor'
import { fieldsFor, enabled } from './fields'
import { effective } from './modules'
import { fieldOwner } from './preparation'
import { grouped, groupScope } from './valueLinks'
import { fallback, inheritedKeys } from './groupValues'
import { isSize, sizeKey } from './size'
import { primaryKeys } from './parameterRows'
import { display } from './labels'
import { ranges } from './layers'
import { specs, snapshot } from '../client'
import { resolved } from './resources'
import type { Block } from './types'

// Resolve only the few visible fields here. Full parameter lists are built
// on demand, never for every node in a large viewport.
export function cardProperties(n: Block) {
  const w = doc.value,
    catalog = specs.value
  if (catalog[n.kind]?.version !== n.version) return []
  const values = effective(w, n, catalog)
  const keys = primaryKeys(n, values)
  const restricted = grouped(w, n)
  return keys.flatMap((key) => {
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
    let summary: string | undefined, hint: string | undefined
    if (field.path) {
      if (typeof value === 'string' && value) {
        hint = resolved(value)
        summary = hint.split(/[/\\]/).filter(Boolean).at(-1)
      } else if (catalog[owner.kind].module?.host === 'model') summary = '自动查找'
    } else if (Array.isArray(value)) {
      summary = key.endsWith('.blocks') ? ranges(value as number[]) || '全部层' : display(value)
      hint = value.join(' · ').slice(0, 500) || field.detail
    }
    return [{ owner, key, field, value, placeholder, summary, hint }]
  })
}
