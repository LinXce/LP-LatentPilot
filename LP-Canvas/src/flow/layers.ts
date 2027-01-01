export const projections = ['q', 'k', 'v', 'o', 'ffn_up_gate', 'ffn_down']
export const presets: Record<string, string[]> = {
  all: projections,
  attention: projections.slice(0, 4),
  ffn: projections.slice(4),
  qv: ['q', 'v'],
}
export const layerIds = Array.from({ length: 42 }, (_, i) => i)
export function parseLayers(value: string) {
  const input = value.trim()
  if (!input) return []
  const result = new Set<number>()
  for (const token of input.split(/[,，\s]+/)) {
    const matched = /^(\d{1,2})(?:[-–](\d{1,2}))?$/.exec(token)
    if (!matched) throw Error('请用层号或区间，例如 0-5,12,20-41')
    const first = Number(matched[1]),
      last = Number(matched[2] ?? first)
    if (last >= layerIds.length || first > last) throw Error('层号为 0 到 41，区间需从小到大')
    for (let i = first; i <= last; i++) {
      if (result.has(i)) throw Error('层号重复 ' + i)
      result.add(i)
    }
  }
  return [...result].sort((a, b) => a - b)
}
export function ranges(ids: number[]) {
  const sorted = [...ids].sort((a, b) => a - b)
  const parts: string[] = []
  for (let i = 0; i < sorted.length; i++) {
    const start = sorted[i]
    while (sorted[i + 1] === sorted[i] + 1) i++
    parts.push(start === sorted[i] ? String(start) : start + '-' + sorted[i])
  }
  return parts.join(',')
}
export function estimateLoRA(count: number, names: string[], rank: number) {
  // MOSS Base and SFT, width 3072, FFN width 8192. Preflight uses actual model shapes.
  const size: Record<string, number> = {
    q: 6144,
    k: 6144,
    v: 6144,
    o: 6144,
    ffn_up_gate: 19456,
    ffn_down: 11264,
  }
  return count * rank * names.reduce((n, key) => n + (Object.hasOwn(size, key) ? size[key] : 0), 0)
}
