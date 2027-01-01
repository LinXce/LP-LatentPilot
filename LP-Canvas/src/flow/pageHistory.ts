import type { Binding, Page } from './pages.ts'
import type { Workflow } from './types.ts'
import { exceedsCapacity } from './workflowSize.ts'

export const historyLimit = 70
type HistoryStacks = Pick<Page, 'undo' | 'redo'>

// Each tab owns its two arrays, including while parked in the tray. The editor
// publishes the returned workflow once so the normal draft watcher sees the edit.
export function recordEdit(page: HistoryStacks, current: Workflow, change: Partial<Workflow>) {
  if (exceedsCapacity(change.nodes?.length ?? 0, change.edges?.length ?? 0)) return
  page.undo.push(current)
  if (page.undo.length > historyLimit) page.undo.shift()
  page.redo.length = 0
  const next = { ...current, ...change, revision: current.revision + 1 }
  if (!next.nodes.some((n) => n.kind === 'train' && n.id === next.target)) {
    const targets = next.nodes.filter((n) => n.kind === 'train')
    next.target = targets.length === 1 ? targets[0].id : ''
  }
  return next
}

export function stepHistory(page: HistoryStacks, current: Workflow, back: boolean) {
  const from = back ? page.undo : page.redo
  const next = from.pop()
  if (!next) return
  const to = back ? page.redo : page.undo
  to.push(current)
  return { ...next, id: current.id, revision: current.revision + 1 }
}

// A late save identifies the whole tab, including its history, but must not
// replace newer content, a local rename or an explicitly restored engine.
export function bindHistory(page: Page, oldName: string, binding: Binding, stored: Workflow) {
  page.binding = { id: binding.id, revision: binding.revision }
  const rebind = (w: Workflow) => ({
    ...w,
    id: stored.id,
    name: w.name === oldName ? stored.name : w.name,
    engine: w.engine || stored.engine,
  })
  if (page.flow.id !== stored.id || oldName !== stored.name || !page.flow.engine) {
    for (const stack of [page.undo, page.redo]) {
      for (const [index, w] of stack.entries()) stack[index] = rebind(w)
    }
  }
  page.flow = { ...rebind(page.flow), canvas: stored.canvas }
  return page.flow
}
