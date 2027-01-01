import { tx } from '../i18n/core.ts'
import type { Block, Params, Spec, Workflow, Origin } from './types.ts'

export type StartKind = 'state' | 'weights'
export function startField(key: string) {
  return key === 'resume.state' || key === 'resume.weights'
}

function savedOrigin(p: Params): Origin | undefined {
  const { run_id, asset, sha256, step, ema } = p
  if (
    typeof run_id === 'string' &&
    /^[\w-]{1,128}$/.test(run_id) &&
    typeof asset === 'string' &&
    typeof sha256 === 'string' &&
    typeof step === 'number' &&
    Number.isSafeInteger(step) &&
    typeof ema === 'boolean'
  )
    return { run_id, asset, sha256, step, ema }
}

// Each mode retains its own file and provenance in the editor only. A checkpoint
// directory must never be submitted as weights or inherit the other file's identity.
export function changeStart(w: Workflow, n: Block, next: StartKind, specs: Record<string, Spec>) {
  if (n.kind === next || (n.kind !== 'state' && n.kind !== 'weights')) return
  if (specs[next]?.version !== 1 || n.version !== 1 || !specs[next].outputs.some((p) => p.id === next))
    throw Error(tx('当前引擎不支持这个训练起点'))
  const edges = w.edges.map((e) => {
    if (e.source !== n.id) return e
    if (
      e.out !== n.kind ||
      e.port !== 'initial' ||
      !specs.train.inputs.some((p) => p.id === e.port && p.types.includes(next))
    )
      throw Error(tx('当前连线不支持此训练起点，请先检查连接'))
    return { ...e, out: next }
  })
  const drafts = { ...n.drafts }
  const stored = drafts['start_' + next] ?? {}
  delete drafts['start_' + next]
  drafts['start_' + n.kind] = { ...n.params, ...n.origin }
  const key = 'resume.' + next
  const path = stored[key]
  const params: Params = typeof path === 'string' && path ? { [key]: path } : {}
  if (next === 'state' && typeof stored['training.extra_steps'] === 'number')
    params['training.extra_steps'] = stored['training.extra_steps']
  const origin = params[key] ? savedOrigin(stored) : undefined
  const nodes = w.nodes.map((b) => (b.id === n.id ? { ...b, kind: next, params, origin, drafts } : b))
  return { nodes, edges }
}
