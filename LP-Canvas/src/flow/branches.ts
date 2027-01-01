import type { Block, Link, Workflow } from './types.ts'

type Index = {
  byId: Map<string, Block>
  targets: Map<string, Block[]>
  incoming: Map<string, Link[]>
  outgoing: Map<string, Link[]>
}
const cache = new WeakMap<Workflow, Index>()
// Workflows are immutable. Walk the graph once per revision, never per card or training event.
export function branchIndex(w: Workflow) {
  const hit = cache.get(w)
  if (hit) return hit
  const targets = new Map<string, Block[]>(),
    incoming = new Map<string, Link[]>(),
    outgoing = new Map<string, Link[]>()
  for (const e of w.edges) {
    if (!incoming.has(e.target)) incoming.set(e.target, [])
    if (!outgoing.has(e.source)) outgoing.set(e.source, [])
    incoming.get(e.target)!.push(e)
    outgoing.get(e.source)!.push(e)
  }
  for (const t of w.nodes.filter((n) => n.kind === 'train')) {
    const todo = [t.id],
      seen = new Set<string>()
    while (todo.length) {
      const k = todo.pop()!
      if (seen.has(k)) continue
      seen.add(k)
      if (!targets.has(k)) targets.set(k, [])
      targets.get(k)!.push(t)
      for (const e of incoming.get(k) ?? []) todo.push(e.source)
    }
  }
  const idx = { targets, incoming, outgoing, byId: new Map(w.nodes.map((n) => [n.id, n])) }
  cache.set(w, idx)
  return idx
}

export const users = (w: Workflow, id: string) => branchIndex(w).targets.get(id) ?? []
export function targetFor(w: Workflow, n?: Block) {
  if (!n) return w.target
  const tasks = users(w, n.id)
  return tasks.some((t) => t.id === w.target) ? w.target : (tasks[0]?.id ?? w.target)
}

// Clone the shared part of the path, then reconnect the first private node.
// Retain incoming edge order, including ordered subset references and imported defaults.
export function isolate(w: Workflow, key: string, newId = () => crypto.randomUUID().replaceAll('-', '')) {
  const { targets, outgoing } = branchIndex(w)
  const shared = (k: string) =>
    (targets.get(k)?.length ?? 0) > 1 && targets.get(k)!.some((t) => t.id === w.target)
  if (!shared(key)) throw Error('请先选择共享此节点的训练目标')
  const copies = new Map<string, string>()
  const todo = [key]
  while (todo.length) {
    const k = todo.pop()!
    if (copies.has(k) || !shared(k)) continue
    copies.set(k, newId())
    for (const e of outgoing.get(k) ?? []) todo.push(e.target)
  }
  const edges: Link[] = []
  for (const e of w.edges) {
    const source = copies.get(e.source) ?? e.source,
      target = copies.get(e.target)
    if (target) edges.push(e, { ...e, source, target })
    else if (targets.get(e.target)?.some((t) => t.id === w.target)) edges.push({ ...e, source })
    else edges.push(e)
  }
  function fixKeys(n: Block) {
    if (!n.subset_keys) return n
    return {
      ...n,
      subset_keys: Object.fromEntries(
        Object.entries(n.subset_keys).map(([k, v]) => [copies.get(k) ?? k, v]),
      ),
    }
  }
  const nodes = w.nodes.map((n) =>
    !copies.has(n.id) && targets.get(n.id)?.some((t) => t.id === w.target) ? fixKeys(n) : n,
  )
  for (const n of w.nodes) {
    const copy = copies.get(n.id)
    if (!copy) continue
    const next = fixKeys({ ...n, id: copy, x: n.x + 34, y: n.y + 232, group: undefined })
    while (nodes.some((m) => Math.abs(m.x - next.x) < 252 && Math.abs(m.y - next.y) < 226)) next.y += 232
    nodes.push(next)
  }
  if (nodes.length > 1000 || edges.length > 4000) throw Error('拆分会超出工作流容量')
  return { nodes, edges, selected: copies.get(key)! }
}
