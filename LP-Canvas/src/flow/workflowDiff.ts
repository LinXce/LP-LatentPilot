import { tx } from '../i18n/core.ts'
import type { Block, Spec, Workflow } from './types.ts'
import { label } from './labels.ts'

export type Change = { section: string; title: string; key: string; old: string; next: string }

// Object key ordering is incidental. The order of entries in a multi-input socket
// or an array (e.g. a prompt list or a block schedule) can affect training.
function value(raw: unknown) {
  if (raw === undefined) return tx('未设置')
  return JSON.stringify(raw, (_, v) =>
    v && typeof v === 'object' && !Array.isArray(v)
      ? Object.fromEntries(
          Object.keys(v)
            .sort()
            .map((k) => [k, v[k]]),
        )
      : v,
  )
}
function inputs(w: Workflow) {
  const byNode = new Map<string, Map<string, string[]>>()
  for (const e of w.edges) {
    let ports = byNode.get(e.target)
    if (!ports) byNode.set(e.target, (ports = new Map()))
    const sources = ports.get(e.port) ?? []
    sources.push(e.source + '.' + e.out)
    ports.set(e.port, sources)
  }
  return byNode
}

const settings = {
  get label() {
    return tx('节点名称')
  },
  get version() {
    return tx('节点版本')
  },
  get acceleration() {
    return tx('加速策略')
  },
  get group() {
    return tx('所属分组')
  },
  get bundle() {
    return tx('子工作流')
  },
  get origin() {
    return tx('权重来源')
  },
  get subset_keys() {
    return tx('子集覆盖字段')
  },
  get subset_list() {
    return tx('子集列表')
  },
  get subset_defaults() {
    return tx('子集默认值')
  },
  get inactive() {
    return tx('未启用参数')
  },
  get drafts() {
    return tx('其他模式草稿')
  },
} as const
const layout = (n: Block) => [
  n.x,
  n.y,
  n.folded ?? false,
  n.card_scale ?? 1,
  n.card_width,
  n.card_rows ?? 'all',
]

export function workflowDiff(a: Workflow, b: Workflow, specs: Record<string, Spec> = {}) {
  const changes: Change[] = []
  let section = tx('工作流')
  function compare(title: string, key: string, x: unknown, y: unknown) {
    const old = value(x),
      next = value(y)
    if (old !== next) changes.push({ section, title, key, old, next })
  }
  compare(tx('当前训练目标'), 'target', a.target, b.target)
  compare(tx('引擎版本'), 'engine', a.engine, b.engine)
  compare(tx('备注'), 'note', a.note, b.note)
  compare(tx('来源训练'), 'from_run', a.from_run, b.from_run)
  const before = new Map(a.nodes.map((n) => [n.id, n]))
  const after = new Map(b.nodes.map((n) => [n.id, n]))
  const oldEdges = inputs(a),
    newEdges = inputs(b)
  for (const id of new Set([...before.keys(), ...after.keys()])) {
    const x = before.get(id),
      y = after.get(id),
      n = (y ?? x)!
    section = (n.label || specs[n.kind]?.title || n.kind) + ' · ' + id.slice(0, 7)
    compare(tx('节点类型'), 'kind', x?.kind, y?.kind)
    for (const key of new Set([...Object.keys(x?.params ?? {}), ...Object.keys(y?.params ?? {})]))
      compare(label(key), key, x?.params[key], y?.params[key])
    for (const [key, title] of Object.entries(settings)) {
      const k = key as keyof typeof settings
      compare(title, key, x?.[k], y?.[k])
    }
    const prev = oldEdges.get(id),
      now = newEdges.get(id)
    for (const key of new Set([...(prev?.keys() ?? []), ...(now?.keys() ?? [])]))
      compare(tx('输入连线'), key, prev?.get(key), now?.get(key))
    if (x && y) compare(tx('节点位置与尺寸'), 'layout', layout(x), layout(y))
  }
  return changes
}
