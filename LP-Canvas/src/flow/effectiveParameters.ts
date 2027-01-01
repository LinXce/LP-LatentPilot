import { engineMessage } from '../i18n/engine.ts'
import { tx } from '../i18n/core.ts'
import { placementKeys } from './conditional.ts'
import { autoCheckpointKey, checkpointKey } from './checkpointMode.ts'
import { dataSearchTerm } from './dataNames.ts'
import { epochs, steps } from './duration.ts'
import { label } from './labels.ts'
import { placementEstimate, type Check } from './checkReport.ts'
import type { Capabilities, Workflow } from './types.ts'

const controlledReserves = new Set([
  'runtime.text_reserve_gib',
  'runtime.train_reserve_gib',
  'runtime.vram_budget_gib',
])

function placementValue(key: string, value: unknown, count?: number) {
  if (key === 'runtime.offload_blocks') return count == null ? tx('全部') : String(count)
  return controlledReserves.has(key) ? tx('不使用') : String(value)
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
  const placement = placementEstimate(report.estimates)
  const hidden = Number(cfg.training?.max_epochs) > 0 ? steps : epochs
  const kinds = new Map(flow?.nodes.map((node) => [node.id, node.kind]))
  const rows = []
  for (const [key, source] of Object.entries(sources)) {
    const parts = key.split('.')
    if (parts.length !== 2 || key === hidden) continue
    if (key === autoCheckpointKey) continue
    if (key === checkpointKey && cfg.runtime?.auto_checkpoint && cfg.training?.gradient_checkpointing) {
      const plan = report.estimates?.schedule
      const title = label(key)
      const text = plan?.checkpoint_eager
        ? tx('自动 · 预计免重算')
        : plan?.checkpoint_reason
          ? tx('自动 · {0}', engineMessage(plan.checkpoint_reason))
          : tx('自动')
      const src = sources[autoCheckpointKey] ?? source
      const name = report.acceleration?.changes.auto_checkpoint ? tx('训练加速 · 策略') : tx('训练加速')
      rows.push({
        key,
        src,
        name,
        field: key,
        title,
        text,
        search: (title + key + autoCheckpointKey + name).toLowerCase(),
        searchValue: text.toLowerCase(),
      })
      continue
    }
    if (key === 'runtime.adaptive_cache_policy' && !cfg.runtime?.adaptive_cache) continue
    const value = cfg[parts[0]]?.[parts[1]]
    const controlled = cfg.runtime?.low_vram && placementKeys.includes(key)
    const field = controlled ? 'runtime.low_vram' : key
    const src = controlled ? (sources[field] ?? 'default') : source
    const name = controlled
      ? tx('极低显存模式')
      : parts[0] === 'runtime' &&
          report.acceleration &&
          Object.hasOwn(report.acceleration.changes, parts[1])
        ? tx(
            '训练加速 · {0}',
            report.acceleration.source === 'history' &&
              Object.hasOwn(report.acceleration.evidence?.changes ?? {}, parts[1])
              ? tx('本机测速')
              : tx('策略'),
          )
        : source === 'default'
          ? tx('引擎默认')
          : source === 'service'
            ? tx('本机服务')
            : (specs[kinds.get(source) ?? '']?.title ?? source)
    const text = controlled
      ? placementValue(key, value, placement.blocks)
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
  if (input === tx('引擎默认')) return rows.filter((row) => row.name === input)
  const query = input.toLowerCase()
  const term = dataSearchTerm(query)
  return rows.filter((row) => row.search.includes(term) || row.searchValue.includes(query))
}
