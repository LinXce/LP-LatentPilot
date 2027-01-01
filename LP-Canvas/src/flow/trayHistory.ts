import { tx } from '../i18n/core.ts'
import type { Workflow } from './types'
import { modified, type Page } from './pages'
import { historyLimit } from './pageHistory'
import { readWorkflow } from './graph'

// A parked desktop WebView is destroyed. The normal draft remains the source
// of truth. This short-lived record restores only editor history and selection.
const slot = 'lp.canvas.park.v1'
export type Session = {
  selected: string[]
  edge: string
  library: boolean
  inspector: boolean
  parameterMode?: boolean
  editorView?: 'canvas' | 'panel' | 'simple'
  panel: boolean
  tab: string
}
export function parkHistory(
  current: Workflow,
  undo: Workflow[],
  redo: Workflow[],
  ui: Session,
  pages: Page[] = [],
) {
  try {
    // Do not build a giant JSON blob for dozens of large graphs. The safe
    // fallback is to keep the current renderer suspended in the tray.
    let size = 0
    const encode = (rows: Workflow[]) =>
      rows.map((w) => {
        const value = JSON.stringify(w)
        size += value.length
        if (size > 2_000_000) throw Error('History too large')
        return value
      })
    // Keep a pointer to the saved state if it's in the undo/redo stack.
    // After deserialization the arrays no longer share their old identity.
    const savedIndex = (page?: Page) =>
      page?.baseline && modified(page)
        ? [...page.undo, ...page.redo].findIndex((w) => !modified(page, w))
        : undefined
    const active = pages.find((p) => p.undo === undo)
    const record = {
      id: current.id,
      revision: current.revision,
      key: active?.key,
      savedIndex: savedIndex(active),
      background: pages
        .filter((p) => p.undo !== undo && (p.undo.length || p.redo.length))
        .map((p) => ({
          key: p.key,
          id: p.flow.id,
          revision: p.flow.revision,
          savedIndex: savedIndex(p),
          undo: encode(p.undo),
          redo: encode(p.redo),
        })),
      undo: encode(undo),
      redo: encode(redo),
      ui,
    }
    localStorage.setItem(slot, JSON.stringify(record))
    return true
  } catch {
    return false
  }
}

export function resumeHistory(current: Workflow, undo: Workflow[], redo: Workflow[], pages: Page[] = []) {
  if (typeof location === 'undefined' || location.hash !== '#tray') return
  try {
    const item = localStorage.getItem(slot)
    if (!item) return
    localStorage.removeItem(slot)
    history.replaceState(null, '', location.pathname + location.search)
    const record = JSON.parse(item)
    if (record.id !== current.id || record.revision !== current.revision) return
    const ui = record.ui as Session
    if (
      !Array.isArray(ui.selected) ||
      !ui.selected.every((id) => typeof id === 'string') ||
      typeof ui.edge !== 'string' ||
      typeof ui.panel !== 'boolean' ||
      typeof ui.tab !== 'string' ||
      typeof ui.library !== 'boolean' ||
      typeof ui.inspector !== 'boolean'
    )
      return
    const active = pages.find((p) => p.key === record.key && p.undo === undo)
    if (record.key && !active) return
    const decode = (r: { undo: string[]; redo: string[]; savedIndex?: number }) => {
      if (!Array.isArray(r.undo) || !Array.isArray(r.redo) || r.undo.length + r.redo.length > historyLimit)
        throw Error(tx('无效的页签历史'))
      const back = r.undo.map(readWorkflow),
        forward = r.redo.map(readWorkflow)
      const index = r.savedIndex
      const baseline =
        index !== undefined && Number.isSafeInteger(index) && index >= 0
          ? index < back.length
            ? back[index]
            : forward[index - back.length]
          : undefined
      return { undo: back, redo: forward, baseline }
    }
    const restored = [{ page: active, undo, redo, data: decode(record) }]
    const remaining = new Map(pages.filter((p) => p.undo !== undo).map((p) => [p.key, p]))
    for (const other of record.background ?? []) {
      const page = remaining.get(other.key)
      if (!page || page.flow.id !== other.id || page.flow.revision !== other.revision) return
      remaining.delete(page.key)
      restored.push({ page, undo: page.undo, redo: page.redo, data: decode(other) })
    }
    for (const entry of restored) {
      entry.undo.push(...entry.data.undo)
      entry.redo.push(...entry.data.redo)
      if (entry.page && !entry.page.baseline) entry.page.baseline = entry.data.baseline
    }
    return ui
  } catch {
    // Never replace a valid current draft with a malformed history record.
    return
  }
}
export function forgetParkedHistory() {
  try {
    localStorage.removeItem(slot)
  } catch {
    /* Storage disabled. */
  }
}
