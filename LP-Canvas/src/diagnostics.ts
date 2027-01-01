import { api, online, roots, snapshot } from './client'
import { doc, saveText } from './flow/editor'
import { check } from './flow/preflight'
import { activeCount, paused, target } from './run/state'
import { offline } from './flow/catalog'

export interface EnvironmentReport {
  engine_version: string
  installed_version?: string | null
  python: string
  dependencies: Record<string, string | null>
  errors?: string[]
  warnings?: string[]
  lock?: {
    managed: boolean
    count: number
    differences: { package: string; expected: string; version: string | null }[]
    lock_changed: boolean
  } | null
}

export function environmentReport() {
  return api<EnvironmentReport>('/diagnostics')
}

// Build a report only from an allowlist. Never serialize the workflow, logs,
// user-provided labels, raw errors, prompts, file names, IDs or credentials.
export async function exportDiagnostics() {
  const caps = snapshot.value.capabilities
  const session = online.value && caps.features.includes('diagnostics')
  const environment = session ? await environmentReport() : undefined
  const status = target.value
  const task = status
    ? {
        state: status.status,
        stage: status.stage,
        device: status.device,
        base_model: status.base_model,
        adapter: status.adapter,
        step: status.progress?.step,
        total: status.plan.total_steps,
        epoch: status.progress?.epoch,
        sample_errors: status.result?.metrics?.sample_errors,
        peak_allocated_mib: status.result?.metrics?.peak_allocated_mib,
        integrity: status.result?.integrity,
      }
    : undefined
  const resources = Object.fromEntries(
    ['models', 'data', 'output', 'cache', 'restore', 'imports'].map((role) => {
      const subset = roots.value.filter((x) => x.role === role)
      return [role, { count: subset.length, missing: subset.filter((x) => !x.available).length }]
    }),
  )
  const report = {
    created: new Date().toISOString(),
    canvas: __CANVAS_VERSION__,
    connected: online.value,
    api: online.value ? caps.api : null,
    engine: online.value ? caps.engine_version : null,
    environment,
    workflow: {
      format: doc.value.format,
      nodes: doc.value.nodes.length,
      edges: doc.value.edges.length,
      unknown: doc.value.nodes.filter((n) => offline.capabilities.nodes[n.kind]?.version !== n.version)
        .length,
    },
    resources,
    preflight: {
      state: check.value?.state,
      scope: check.value?.scope,
      error_code: check.value?.error?.code,
      missing_count: check.value?.models?.missing.length,
    },
    queue: { paused: paused.value, active: activeCount.value },
    task,
  }
  saveText('lp-diagnostics-' + report.created.slice(0, 10) + '.json', JSON.stringify(report, null, 2))
}
