import { tx } from '../i18n/core.ts'
import type { Workflow } from './types.ts'
import { offline, readWorkflow, upstream } from './graph.ts'
import { inlineParams } from './modules.ts'
import { isSinkLink } from './outputLinks.ts'
import { branchIndex } from './branches.ts'
import { workflowBytes } from './workflowSize.ts'

export async function readWorkflowFile(file: File): Promise<Workflow> {
  if (file.size > workflowBytes) throw Error(tx('工作流超过 2 MiB'))
  try {
    return readWorkflow(await file.text())
  } catch (e) {
    if (e instanceof SyntaxError)
      throw Error(tx('无法解析工作流 JSON，请检查文件是否完整。当前画布已保留。'))
    throw e
  }
}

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
      fields.set(tx('{0} · 节点', n.id), n.kind + ' / ' + n.version)
      if (n.kind === 'runtime') fields.set(tx('{0} · 加速策略', n.id), n.acceleration ?? 'custom')
      for (const [key, value] of Object.entries(n.params)) fields.set(n.id + ' · ' + key, value)
      if (n.origin) fields.set(tx('{0} · 恢复身份', n.id), n.origin.sha256)
      if (n.subset_defaults) fields.set(tx('{0} · 数据集默认值', n.id), n.subset_defaults)
    }
    for (const e of branchIndex(w).dependencies) {
      if (!seen.has(e.target)) continue
      const key =
        e.target +
        (isSinkLink(e)
          ? ' · ' + { output: tx('保存'), sample: tx('采样'), checkpoint: tx('检查点') }[e.port]
          : tx(' · 输入 {0}', e.port))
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
