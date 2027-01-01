import { computed, ref } from 'vue'
import { resolved } from '../flow/resources'
import { representative, type Entry } from './collections'

const normalize = (value: string) => value.normalize('NFKC').toLowerCase().replaceAll('\\', '/')

function searchFields(entry: Entry) {
  const fields = [normalize(entry.name)]
  for (const [key, value] of Object.entries(entry.params)) {
    if (key !== 'data.directory' && key !== 'data.mask_directory' && !key.startsWith('model.')) continue
    for (const path of Array.isArray(value) ? value : [value])
      if (typeof path === 'string' && path.startsWith('@')) fields.push(normalize(resolved(path)))
  }
  return fields
}

export function useChoiceFilter(getEntries: () => Entry[], query = ref('')) {
  const rows = computed(() =>
    getEntries().map((entry, i) => ({
      entry,
      i,
      path: resolved(representative(entry.params)),
    })),
  )
  // Build only on the first search. Resource edits, moves and translated
  // status labels invalidate this list together with their source fields.
  const fields = computed(() => rows.value.map(({ entry }) => searchFields(entry)))
  const choices = computed(() => {
    const words = normalize(query.value).trim().split(/\s+/).filter(Boolean)
    if (!words.length) return rows.value
    const index = fields.value
    // A number in an unrelated path must not complete a partial group name.
    return rows.value.filter(({ i }) => index[i].some((text) => words.every((word) => text.includes(word))))
  })
  return { query, choices }
}
