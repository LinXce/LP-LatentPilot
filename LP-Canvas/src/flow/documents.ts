import type { Workflow } from './types.ts'
import { offline, upstream } from './graph.ts'
import { inlineParams } from './modules.ts'

// Local drafts never belong to an engine request or an exported template.
export function exchange(w: Workflow, engine: string): Workflow {
  return {
    ...w,
    engine: w.engine || engine,
    ...(typeof __CANVAS_VERSION__ === 'string' ? { canvas: __CANVAS_VERSION__ } : {}),
    nodes: w.nodes.map((n) => {
      if (offline.capabilities.nodes[n.kind]?.version !== n.version) return n
      const b = { ...n, params: inlineParams(w, n) }
      delete b.drafts
      delete b.inactive
      return b
    }),
  }
}

export function differences(a: Workflow, b: Workflow, tid: string) {
  const collect = (w: Workflow) => {
    const seen = upstream(w, tid)
    const fields = new Map<string, unknown>()
    for (const n of w.nodes) {
      if (!seen.has(n.id)) continue
      fields.set(n.id + ' · 节点', n.kind + ' / ' + n.version)
      for (const [key, value] of Object.entries(n.params)) fields.set(n.id + ' · ' + key, value)
      if (n.origin) fields.set(n.id + ' · 恢复身份', n.origin.sha256)
      if (n.subset_defaults) fields.set(n.id + ' · 数据集默认值', n.subset_defaults)
    }
    for (const e of w.edges) {
      if (!seen.has(e.target)) continue
      const key = e.target + ' · 输入 ' + e.port
      fields.set(key, [...((fields.get(key) as string[] | undefined) ?? []), e.source + '.' + e.out])
    }
    return fields
  }
  const old = collect(a),
    next = collect(b)
  return [...new Set([...old.keys(), ...next.keys()])]
    .filter((k) => JSON.stringify(old.get(k)) !== JSON.stringify(next.get(k)))
    .map((key) => ({ key, before: old.get(key), after: next.get(key) }))
}
