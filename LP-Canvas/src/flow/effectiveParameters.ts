import { placementKeys } from './conditional.ts'
import { dataSearchTerm } from './dataNames.ts'
import { epochs, steps } from './duration.ts'
import { label } from './labels.ts'
import type { Check } from './checkReport.ts'
import type { Capabilities, Workflow } from './types.ts'

const controlledReserves = new Set([
  'runtime.text_reserve_gib',
  'runtime.train_reserve_gib',
  'runtime.vram_budget_gib',
])

function placementValue(key: string, value: unknown, count?: number) {
  if (key === 'runtime.offload_blocks') return count == null ? '全部' : String(count)
  return controlledReserves.has(key) ? '不使用' : String(value)
}

// Build once per checked snapshot. Editing the search box must not traverse
// the graph, resolve the same source node again or stringify large prompt lists.
export function effectiveParameters(
  report: Check | undefined,
  flow: Workflow | undefined,
  specs: Capabilities['nodes'],
) {
  const cfg = report?.effective
  if (!cfg) return []
  const sources = report.sources ?? {}
  const hidden = Number(cfg.training?.max_epochs) > 0 ? steps : epochs
  const kinds = new Map(flow?.nodes.map((node) => [node.id, node.kind]))
  const rows = []
  for (const [key, source] of Object.entries(sources)) {
    const parts = key.split('.')
    if (parts.length !== 2 || key === hidden) continue
    const value = cfg[parts[0]]?.[parts[1]]
    const controlled = cfg.runtime?.low_vram && placementKeys.includes(key)
    const field = controlled ? 'runtime.low_vram' : key
    const src = controlled ? (sources[field] ?? 'default') : source
    const name = controlled
      ? '极低显存模式'
      : parts[0] === 'runtime' &&
          report.acceleration &&
          Object.hasOwn(report.acceleration.changes, parts[1])
        ? '训练加速 · ' +
          (report.acceleration.source === 'history' &&
          Object.hasOwn(report.acceleration.evidence?.changes ?? {}, parts[1])
            ? '本机测速'
            : '策略')
        : source === 'default'
          ? '引擎默认'
          : source === 'service'
            ? '本机服务'
            : (specs[kinds.get(source) ?? '']?.title ?? source)
    const text = controlled
      ? placementValue(key, value, report.estimates?.offloaded_blocks)
      : Array.isArray(value)
        ? JSON.stringify(value)
        : String(value ?? '')
    const title = label(key)
    rows.push({
      key,
      src,
      field,
      name,
      text,
      title,
      search: (title + key + name).toLowerCase(),
      searchValue: text.toLowerCase(),
    })
  }
  return rows
}

export function filterParameters(rows: ReturnType<typeof effectiveParameters>, input: string) {
  if (!input) return rows
  if (input === '引擎默认') return rows.filter((row) => row.name === input)
  const query = input.toLowerCase()
  const term = dataSearchTerm(query)
  return rows.filter((row) => row.search.includes(term) || row.searchValue.includes(query))
}
