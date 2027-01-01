// Regenerate only when deliberately refreshing the collation data. Node's ICU
// provides pinyin index markers. Ship only the ordered characters so the Python
// service needs neither a locale change nor an online transliteration service.
import assert from 'node:assert/strict'
import { writeFileSync } from 'node:fs'

const collator = new Intl.Collator('zh-Hans-CN-u-co-pinyin')
const alphabet = 'ABCDEFGHJKLMNOPQRSTWXYZ'
const markers = [...alphabet].map(letter => '\ufdd0' + letter)
const han = Array.from({ length: 0xa000 - 0x4e00 }, (_, i) => String.fromCharCode(0x4e00 + i))
const sorted = [...han, ...markers].sort(collator.compare)
const groups = {}
for (const [i, marker] of markers.entries()) {
  const first = sorted.indexOf(marker) + 1
  // Unassigned and non-phonetic symbols follow the final 'zuo' group.
  const end = markers[i + 1] ? sorted.indexOf(markers[i + 1]) : sorted.indexOf('咗') + 1
  assert(first > 0 && end > first)
  groups[alphabet[i].toLowerCase()] = sorted.slice(first, end).join('')
}
const chars = Object.values(groups).join('')
assert(chars.length >= 20000 && new Set(chars).size === chars.length)
for (const [letter, name] of Object.entries({ a: '安', b: '白', m: '模', x: '型', z: '中' }))
  assert(groups[letter].includes(name))
writeFileSync(new URL('../src/lp_service/pinyin.json', import.meta.url), JSON.stringify(groups, null, 2) + '\n')
console.log(chars.length, 'Han characters in', markers.length, 'pinyin initial groups')
