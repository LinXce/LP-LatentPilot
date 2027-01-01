import { durationConflict, isDuration } from './duration'
import { warmupConflict, isWarmup } from './warmup'
import { unitFor } from './parameterUnits'
import { doc, edit, focus, readonly, select } from './editor'
import { newBlock, link } from './graph'
import { adapterKey } from './catalog'
import { doraKey, plusKey } from './adapterMode'
import { providers, providerFor, shareable } from './valueLinks'
import type { Block, Field } from './types'
import { height, width } from './visual'
import { specs } from '../client'
export function promotable(n: Block, k: string, f: Field) {
  if (n.kind === 'adapter' && k === adapterKey)
    return (
      f.choices.includes('dora') &&
      (n.params[k] ?? 'lora') === 'lora' &&
      !providers(doc.value, n).has(doraKey)
    )
  // Relative image names are scoped to one dataset. Keep existing links readable.
  if (k === 'data.edits') return false
  if (isDuration(k) && durationConflict(n.params)) return false
  if (isWarmup(k) && warmupConflict(n.params)) return false
  return n.kind !== 'value' && specs.value[n.kind]?.inputs.some((p) => p.id === 'value') && shareable(k, f)
}
export function promote(n: Block, k: string, f: Field) {
  if (readonly.value || !promotable(n, k, f) || providerFor(providers(doc.value, n), k)) return
  const w = doc.value
  // The selector can expose the DoRA flag. Never wire the UI-only algorithm name.
  if (n.kind === 'adapter' && k === adapterKey) k = doraKey
  const v = newBlock('value', n.x - 300, n.y, { [k]: n.params[k] ?? (k === doraKey ? false : f.default) })
  if (k === plusKey && n.inactive?.[k] !== undefined) v.inactive = { [k]: n.inactive[k] }
  for (const other of unitFor(k)?.keys ?? [])
    if (other !== k && n.inactive?.[other] !== undefined)
      v.inactive = { ...v.inactive, [other]: n.inactive[other] }
  for (const adj of [...w.nodes].sort((a, b) => a.y - b.y)) {
    if (v.x + width(v) + 18 <= adj.x || v.x >= adj.x + width(adj) + 18) continue
    if (v.y + height(v) + 18 > adj.y && v.y < adj.y + height(adj) + 18) v.y = adj.y + height(adj) + 18
  }
  if (edit({ nodes: [...w.nodes, v], edges: [...w.edges, link(v.id, n.id, 'value')] })) {
    select(v.id)
    focus.value = { id: v.id }
  }
}
