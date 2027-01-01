import { tx } from '../i18n/core.ts'
import type { Block, Link, Workflow } from './types.ts'
import { orientSaveLinks } from './outputLinks.ts'
import { exceedsCapacity } from './workflowSize.ts'

type Index = {
  byId: Map<string, Block>
  targets: Map<string, Block[]>
  incoming: Map<string, Link[]>
  outgoing: Map<string, Link[]>
  dependencies: Link[]
  parents: Map<string, Link[]>
  consumers: Map<string, Link[]>
}
const cache = new WeakMap<Workflow, Index>()
// Workflows are immutable. Walk the graph once per revision, never per card or training event.
function adjacency(edges: Link[]) {
  const incoming = new Map<string, Link[]>(),
    outgoing = new Map<string, Link[]>()
  for (const e of edges) {
    if (!incoming.has(e.target)) incoming.set(e.target, [])
    if (!outgoing.has(e.source)) outgoing.set(e.source, [])
    incoming.get(e.target)!.push(e)
    outgoing.get(e.source)!.push(e)
  }
  return { incoming, outgoing }
}

export function branchIndex(w: Workflow) {
  const hit = cache.get(w)
  if (hit) return hit
  const targets = new Map<string, Block[]>()
  const ports = adjacency(w.edges)
  const byId = new Map(w.nodes.map((n) => [n.id, n]))
  const dependencies = orientSaveLinks(w, 'execution', byId)
  const { incoming: parents, outgoing: consumers } =
    dependencies === w.edges ? ports : adjacency(dependencies)
  for (const t of w.nodes.filter((n) => n.kind === 'train')) {
    const todo = [t.id],
      seen = new Set<string>()
    while (todo.length) {
      const k = todo.pop()!
      if (seen.has(k)) continue
      seen.add(k)
      if (!targets.has(k)) targets.set(k, [])
      targets.get(k)!.push(t)
      for (const e of parents.get(k) ?? []) todo.push(e.source)
    }
  }
  const idx = { targets, ...ports, dependencies, parents, consumers, byId }
  cache.set(w, idx)
  return idx
}

export const users = (w: Workflow, id: string) => branchIndex(w).targets.get(id) ?? []
export function targetFor(w: Workflow, n?: Block) {
  if (!n) return w.target
  const tasks = users(w, n.id)
  return tasks.some((t) => t.id === w.target) ? w.target : (tasks[0]?.id ?? w.target)
}

// Remap only the copied datasets. A split branch or a partial selection can
// still refer to its original inputs. Preserve their imported overrides.
export function remapSubsetKeys(n: Block, copies: ReadonlyMap<string, string>) {
  if (!n.subset_keys) return n
  return {
    ...n,
    subset_keys: Object.fromEntries(Object.entries(n.subset_keys).map(([k, v]) => [copies.get(k) ?? k, v])),
  }
}

// Clone the shared part of the path, then reconnect the first private node.
// Retain incoming edge order, including ordered subset references and imported defaults.
export function isolate(w: Workflow, key: string, newId = () => crypto.randomUUID().replaceAll('-', '')) {
  const { targets, consumers, dependencies } = branchIndex(w)
  const shared = (k: string) =>
    (targets.get(k)?.length ?? 0) > 1 && targets.get(k)!.some((t) => t.id === w.target)
  if (!shared(key)) throw Error(tx('请先选择共享此节点的训练目标'))
  const copies = new Map<string, string>()
  const todo = [key]
  while (todo.length) {
    const k = todo.pop()!
    if (copies.has(k) || !shared(k)) continue
    copies.set(k, newId())
    for (const e of consumers.get(k) ?? []) todo.push(e.target)
  }
  const edges: Link[] = []
  for (const e of dependencies) {
    const source = copies.get(e.source) ?? e.source,
      target = copies.get(e.target)
    if (target) edges.push(e, { ...e, source, target })
    else if (targets.get(e.target)?.some((t) => t.id === w.target)) edges.push({ ...e, source })
    else edges.push(e)
  }
  const nodes = w.nodes.map((n) =>
    !copies.has(n.id) && targets.get(n.id)?.some((t) => t.id === w.target) ? remapSubsetKeys(n, copies) : n,
  )
  for (const n of w.nodes) {
    const copy = copies.get(n.id)
    if (!copy) continue
    const next = remapSubsetKeys(
      { ...n, id: copy, x: n.x + 34, y: n.y + 232, group: undefined, bundle: undefined },
      copies,
    )
    while (nodes.some((m) => Math.abs(m.x - next.x) < 252 && Math.abs(m.y - next.y) < 226)) next.y += 232
    nodes.push(next)
  }
  if (exceedsCapacity(nodes.length, edges.length)) throw Error(tx('拆分会超出工作流容量'))
  return { nodes, edges: orientSaveLinks({ nodes, edges }, 'canvas'), selected: copies.get(key)! }
}
