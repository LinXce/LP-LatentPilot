import { shallowRef } from 'vue'
import { notify } from '../client'
import { example, readWorkflow, id } from './graph'
import type { Workflow } from './types'

const primary = 'lp.canvas.workflow.v1',
  archive = primary + '.recent.',
  secondary = primary + '.recovery.'
let key = primary,
  last: string | null = null
type Recent = { key: string; name: string; updated: number }
export const recent = shallowRef<Recent[]>([])
export function refreshRecent() {
  try {
    recent.value = Object.keys(localStorage)
      .filter((k) => k.startsWith(archive) || k.startsWith(secondary))
      .map((k) => {
        try {
          const w = readWorkflow(localStorage.getItem(k)!)
          const prefix = k.startsWith(archive) ? archive : secondary
          const stamp = Number(k.slice(prefix.length).split('.')[0])
          const updated = Number.isFinite(new Date(stamp).getTime()) ? stamp : 0
          return { key: k, name: w.name, updated }
        } catch {
          return null
        }
      })
      .filter((x): x is Recent => !!x)
      .sort((a, b) => b.updated - a.updated || b.key.localeCompare(a.key))
  } catch {
    recent.value = []
  }
}
function recovery() {
  key = secondary + Date.now() + '.' + id()
  last = null
}
export function restore() {
  try {
    refreshRecent()
    last = localStorage.getItem(key)
    if (last) return readWorkflow(last)
  } catch {
    recovery()
    notify('本地草稿无法解析，已保留原件。编辑后将另存副本。')
  }
  return example()
}
export function getRecent(k: string) {
  const raw = localStorage.getItem(k)
  if (!raw) throw Error('没有找到此草稿，请刷新后重试')
  return readWorkflow(raw)
}
export function archiveDraft(w: Workflow) {
  try {
    const data = JSON.stringify(w)
    const known = Object.keys(localStorage)
      .filter((k) => k.startsWith(archive))
      .sort()
      .reverse()
    const ids = known.filter((k) => k.endsWith('.' + w.id))
    // Write first. If the quota runs out, preserve the previous document.
    const dest = archive + Date.now() + '.' + w.id
    localStorage.setItem(dest, data)
    for (const k of new Set([...ids, ...known.filter((k) => !ids.includes(k)).slice(7)]))
      if (k !== dest) localStorage.removeItem(k)
    refreshRecent()
  } catch {
    notify('暂时无法存储最近工作流，仍可撤销或另存本地文件')
  }
}
// A recovery copy can coexist with a newer primary draft from another tab.
// Switching to a different page is safe only when restore() can find this one.
export function restorableDraft() {
  try {
    return key === primary && localStorage.getItem(primary) === last
  } catch {
    return false
  }
}
export function persistDraft(w: Workflow, edited: boolean) {
  const raw = JSON.stringify(w)
  const stored = localStorage.getItem(key)
  if (stored !== last && stored !== raw) {
    if (!edited) return false
    recovery()
    notify('另一个窗口已保存新草稿，本窗口保留在「最近工作流」')
  }
  localStorage.setItem(key, raw)
  last = raw
  if (key !== primary) refreshRecent()
  return true
}
window.addEventListener('storage', (e) => {
  if (e.key?.startsWith(archive) || e.key?.startsWith(secondary)) refreshRecent()
})
