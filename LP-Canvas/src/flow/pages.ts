import { tx } from '../i18n/core.ts'
import { shallowReactive } from 'vue'
import type { Value, Workflow } from './types.ts'
import { id, readWorkflow, restoreEdge } from './graph.ts'
import { encodeWorkflow, fitsWorkflow } from './workflowSize.ts'

// A library record and a graph have different identities. Several imports or
// old library copies may legitimately contain the same workflow id.
export type Binding = { id: string; revision: number }
export type PromptCell = { row: number; axis: 'width' | 'height' }
export type Rejection = {
  node: string
  key: string
  message: string
  previous: Value | undefined
  input: string
  part?: PromptCell
  rateCell?: string
}
export function firstSelection(w: Workflow) {
  if (w.target) return [w.target]
  const input = w.nodes.some((n) => n.kind === 'preview') && w.nodes.find((n) => n.kind === 'subset')
  return input ? [input.id] : []
}
export function makePage(flow: Workflow, source?: Binding, modified = false) {
  return shallowReactive({
    key: id(),
    flow,
    binding: source && { id: source.id, revision: source.revision },
    baseline: modified ? undefined : flow,
    selected: firstSelection(flow),
    edge: '',
    undo: [] as Workflow[],
    redo: [] as Workflow[],
    // This belongs to an open tab, never to an exported workflow or a training request.
    rejected: shallowReactive(new Map<string, Rejection>()),
    saving: false,
  })
}
export type Page = ReturnType<typeof makePage>

export function modified(page: Page, flow = page.flow) {
  const last = page.baseline
  // Edits are immutable. Undo reuses node/edge arrays but advances revision.
  return (
    !last ||
    last.nodes !== flow.nodes ||
    last.edges !== flow.edges ||
    last.name !== flow.name ||
    last.engine !== flow.engine ||
    last.target !== flow.target ||
    last.note !== flow.note
  )
}

// Keep the existing active draft and its 2 MiB limit. Only serialize inactive
// pages on a page change, a save or a dirty-state transition, never on a pan.
export function encodePages(pages: Page[], active: Page) {
  const raw = JSON.stringify(
    pages.map((page) => ({
      key: page.key,
      id: page.flow.id,
      revision: page.flow.revision,
      binding: page.binding,
      dirty: modified(page),
      selected: page.selected,
      edge: page.edge,
      flow: page === active ? undefined : page.flow,
    })),
  )
  // The limit applies per workflow. A group of smaller tabs can exceed it.
  if (!fitsWorkflow(raw)) for (const page of pages) if (page !== active) encodeWorkflow(page.flow)
  return raw
}

export function decodePages(w: Workflow, raw: string | null) {
  const fallback = () => {
    const active = makePage(w, undefined, w.revision > 1)
    return { pages: [active], active }
  }
  if (!raw) return fallback()
  const rows = JSON.parse(raw)
  if (!Array.isArray(rows) || rows.filter((r) => !r.flow).length !== 1) return fallback()
  const index = rows.findIndex((r) => !r.flow)
  const current = rows[index]
  if (current.id !== w.id || (!current.dirty && current.revision !== w.revision)) return fallback()
  const bound = new Set<string>(),
    keys = new Set<string>()
  const pages = rows.map((row) => {
    const flow = row.flow ? readWorkflow(JSON.stringify(row.flow)) : w
    const b = row.binding
    if (
      b &&
      (typeof b.id !== 'string' ||
        !/^[0-9a-f]{32}$/.test(b.id) ||
        !Number.isSafeInteger(b.revision) ||
        b.revision < 1 ||
        bound.has(b.id))
    )
      throw Error(tx('工作流保存信息无效'))
    if (b) bound.add(b.id)
    const page = makePage(flow, b, row.dirty === true)
    if (typeof row.key === 'string' && /^[0-9a-f]{32}$/.test(row.key) && !keys.has(row.key))
      page.key = row.key
    keys.add(page.key)
    if (Array.isArray(row.selected) && row.selected.every((k: unknown) => typeof k === 'string')) {
      const ids = new Set(flow.nodes.map((n) => n.id))
      page.selected = row.selected.filter((key: string) => ids.has(key))
    }
    if (typeof row.edge === 'string') page.edge = restoreEdge(flow, row.edge)
    return page
  })
  return { pages, active: pages[index] }
}
