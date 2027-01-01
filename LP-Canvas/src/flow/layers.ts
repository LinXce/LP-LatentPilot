import { tx } from '../i18n/core.ts'
import { offline, selection } from './graph.ts'
import type { Block, Snapshot, Workflow, ProjectionSchema } from './types.ts'

// Legacy catalogs know MOSS but predate the static projection schema.
const bundled = offline.capabilities.components.base_models!
const standard = bundled[0].projections!
export const presets = standard.targets

export function modelProfile(w: Workflow, n: Block, snapshot: Snapshot = offline) {
  const [id] = selection(w, n)
  const active = snapshot.capabilities.components.base_models?.find((m) => m.id === id)
  const baked = bundled.find((m) => m.id === id)
  const spec = active?.projections ?? baked?.projections
  if (!spec) return
  return { ...spec, id, title: active?.label ?? baked?.label ?? id }
}

export function parseLayers(value: string, depth = standard.depth) {
  const input = value.trim()
  if (!input) return []
  const result = new Set<number>()
  for (const token of input.split(/[,，\s]+/)) {
    const matched = /^(\d+)(?:[-–](\d+))?$/.exec(token)
    if (!matched) throw Error(tx('请用层号或区间，例如 0-5,12'))
    const first = Number(matched[1]),
      last = Number(matched[2] ?? first)
    if (last >= depth || first > last) throw Error(tx('层号为 0 到 {0}，区间需从小到大', depth - 1))
    for (let i = first; i <= last; i++) {
      if (result.has(i)) throw Error(tx('层号重复 {0}', i))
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
export function estimateLoRA(
  count: number,
  names: string[],
  rank: number,
  layout: ProjectionSchema = standard,
) {
  return (
    count *
    rank *
    names.reduce((n, key) => {
      const size = layout.sizes[key]
      return n + (Array.isArray(size) ? size[0] + size[1] : 0)
    }, 0)
  )
}

// An estimate while dragging. The backend uses the actual file shapes and
// reports the final block sizes in preflight, including nonstandard models.
export function estimateBOFT(
  count: number,
  names: string[],
  blockSize: number,
  stages: number,
  layout: ProjectionSchema,
) {
  if (
    !Number.isInteger(blockSize) ||
    blockSize < 0 ||
    blockSize > 64 ||
    blockSize % 2 ||
    !Number.isInteger(stages) ||
    stages < 0 ||
    stages > 16
  )
    return
  let total = 0
  for (const name of names) {
    const rows = layout.sizes[name]?.[1]
    if (!rows) return
    const stride = 2 ** Math.max(0, stages - 1)
    const width = (blockSize ? [blockSize] : [8, 4, 2]).find((n) => rows % (n * stride) === 0)
    if (!width) return
    const depth = stages || (rows % (width * 4) === 0 ? 3 : rows % (width * 2) === 0 ? 2 : 1)
    total += rows * width * depth
  }
  return count * total
}
