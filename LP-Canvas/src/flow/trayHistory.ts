import type { Workflow } from './types'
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
  panel: boolean
  tab: string
}
export function parkHistory(current: Workflow, undo: Workflow[], redo: Workflow[], ui: Session) {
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
    const record = {
      id: current.id,
      revision: current.revision,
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

export function resumeHistory(current: Workflow, undo: Workflow[], redo: Workflow[]) {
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
    if (
      !Array.isArray(record.undo) ||
      !Array.isArray(record.redo) ||
      record.undo.length + record.redo.length > 70
    )
      return
    const back = record.undo.map((value: string) => readWorkflow(value))
    const forward = record.redo.map((value: string) => readWorkflow(value))
    undo.push(...back)
    redo.push(...forward)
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
