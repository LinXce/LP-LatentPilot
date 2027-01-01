import { label } from './labels.ts'
import type { Snapshot } from './types.ts'
import { acceptsField } from './valueLinks.ts'

// Rebuild on catalog changes only. An editable field can live on several nodes.
export function nodeSearch(snapshot: Snapshot) {
  const fields = new Map<string, string>()
  for (const catalog of Object.values(snapshot.catalogs))
    for (const [key, field] of Object.entries(catalog.fields))
      if (!['output.directory', 'data.subsets', 'lora.groups'].includes(key)) fields.set(key, field.owner)
  const index = new Map<string, string>()
  for (const [kind, spec] of Object.entries(snapshot.capabilities.nodes)) {
    const terms = [kind, spec.title]
    if (kind === 'model') terms.push('moss sft base')
    if (kind === 'layer_group' || kind === 'new_lora') terms.push('lora.groups')
    if (kind !== 'value') {
      for (const [key, owner] of fields) {
        if (acceptsField(kind, key, owner, spec)) terms.push(key, label(key))
      }
    }
    index.set(kind, terms.join(' ').toLowerCase())
  }
  return (kind: string, text: string) => index.get(kind)?.includes(text.trim().toLowerCase()) ?? false
}
