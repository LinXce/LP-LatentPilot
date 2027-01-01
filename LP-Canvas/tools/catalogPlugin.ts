import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { normalizePath, type Plugin } from 'vite'

// Repeated field definitions dominate the offline catalog. Split the original
// text at object boundaries, not the parsed data. Joining with the same separator
// preserves escapes, number spelling and field order. JSON.parse still creates
// independent objects for every model and adapter.
function pack(source: string) {
  const doc = JSON.parse(source)
  if (!doc?.capabilities || !doc?.catalogs || Object.keys(doc).length !== 2) return
  const separator = '":{"'
  const dictionary = new Map<string, number>()
  const indices = source.split(separator).map((part) => {
    if (!dictionary.has(part)) dictionary.set(part, dictionary.size)
    return dictionary.get(part)!
  })
  if (dictionary.size === indices.length) return
  return `
    function read(parts, order) {
      return JSON.parse(order.map(i => parts[i]).join(${JSON.stringify(separator)}))
    }
    const data = read(${JSON.stringify([...dictionary.keys()])}, ${JSON.stringify(indices)})
    export const { capabilities, catalogs } = data
    export default data
  `
}

export function catalogPlugin(): Plugin {
  let file: string
  return {
    name: 'lp-offline-catalog',
    // Let Vite validate the JSON and handle ?raw, ?url and file watching.
    enforce: 'post',
    configResolved({ root }) {
      file = normalizePath(resolve(root, 'src/catalog.json'))
    },
    async transform(code, id) {
      if (id !== file) return
      const packed = pack((await readFile(id, 'utf8')).replace(/^\uFEFF/, ''))
      if (!packed || Buffer.byteLength(packed) >= Buffer.byteLength(code)) return
      return { code: packed, map: { mappings: '' } }
    },
  }
}
