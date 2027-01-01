import { tx } from '../i18n/core.ts'
import { shallowRef } from 'vue'
import { notify } from '../notifications'
import { readWorkflow, id } from './graph'
import { defaultWorkflow } from './trainingTemplates'
import type { Workflow } from './types'
import { decodePages, modified } from './pages'
import { encodeWorkflow } from './workflowSize'
import { queueDraft } from './draftFiles'

const primary = 'lp.canvas.workflow.v1',
  archive = primary + '.recent.',
  secondary = primary + '.recovery.'
let key = primary,
  last: string | null = null,
  lastPages: string | null = null
const pageKey = (slot = key) => 'lp.canvas.pages.v1.' + slot
type Recent = { key: string; name: string; updated: number }
export const recent = shallowRef<Recent[]>([])
function copies(slot: string) {
  const raw = localStorage.getItem(slot)
  if (!raw) return []
  const w = readWorkflow(raw)
  const entries = [{ key: slot, flow: w }]
  if (slot.startsWith(secondary)) {
    // Recovery windows share the original slot ids. Keep their drafts separate
    // from the primary window's on-disk copies, even after a tab switch.
    try {
      const { pages, active } = decodePages(w, localStorage.getItem(pageKey(slot)))
      for (const page of pages)
        if (page !== active && modified(page)) entries.push({ key: slot + '#' + page.key, flow: page.flow })
    } catch {
      // An older or damaged tab list must not hide the readable active draft.
    }
  }
  return entries
}
export function refreshRecent() {
  try {
    recent.value = Object.keys(localStorage)
      .filter((k) => k.startsWith(archive) || k.startsWith(secondary))
      .flatMap((k) => {
        try {
          const prefix = k.startsWith(archive) ? archive : secondary
          const stamp = Number(k.slice(prefix.length).split('.')[0])
          const updated = Number.isFinite(new Date(stamp).getTime()) ? stamp : 0
          return copies(k).map(({ key, flow }) => ({ key, name: flow.name, updated }))
        } catch {
          return []
        }
      })
      .sort((a, b) => b.updated - a.updated || b.key.localeCompare(a.key))
  } catch {
    recent.value = []
  }
}
function recovery() {
  key = secondary + Date.now() + '.' + id()
  last = null
  lastPages = null
}
export function restore() {
  let w: Workflow | undefined
  try {
    refreshRecent()
    last = localStorage.getItem(key)
    if (last) w = readWorkflow(last)
    lastPages = localStorage.getItem(pageKey())
    return decodePages(w ?? defaultWorkflow(), w ? lastPages : null)
  } catch {
    recovery()
    notify(tx('本地草稿或页签无法解析，已保留原件。编辑后将另存副本。'))
    return decodePages(w ?? defaultWorkflow(), null)
  }
}
export function getRecent(k: string) {
  const entry = copies(k.split('#')[0]).find((item) => item.key === k)
  if (!entry) throw Error(tx('没有找到此草稿，请刷新后重试'))
  return entry.flow
}
export function archiveDraft(w: Workflow, slot = w.id) {
  try {
    const data = encodeWorkflow(w)
    if (!restorableDraft()) slot = id()
    const known = Object.keys(localStorage)
      .filter((k) => k.startsWith(archive))
      .sort()
      .reverse()
    const ids = known.filter((k) => k.endsWith('.' + slot))
    // Write first. If the quota runs out, preserve the previous document.
    const dest = archive + Date.now() + '.' + slot
    localStorage.setItem(dest, data)
    queueDraft(slot, w)
    for (const k of new Set([...ids, ...known.filter((k) => !ids.includes(k)).slice(7)]))
      if (k !== dest) localStorage.removeItem(k)
    refreshRecent()
    return true
  } catch (error) {
    notify(error instanceof RangeError ? error.message : tx('最近草稿备份失败，请保存到工作流库或导出文件'))
  }
}
// A recovery copy can coexist with a newer primary draft from another tab.
// Switching to a different page is safe only when restore() can find this one.
export function restorableDraft() {
  try {
    return (
      key === primary &&
      localStorage.getItem(primary) === last &&
      localStorage.getItem(pageKey()) === lastPages
    )
  } catch {
    return false
  }
}
export function persistDraft(w: Workflow, edited: boolean, pages: () => string, changed: boolean) {
  const raw = encodeWorkflow(w)
  const stored = localStorage.getItem(key)
  if ((stored !== last && stored !== raw) || localStorage.getItem(pageKey()) !== lastPages) {
    if (!edited) return false
    recovery()
    notify(tx('另一个窗口已保存新草稿，本窗口保留在「最近草稿」'))
  }
  const state = changed || !lastPages ? pages() : lastPages
  // Keep a draft and its library binding together, including on quota failures.
  // When closing a large tab, free the larger side of the pair first.
  const previous = last
  const shrink = state.length < (lastPages?.length ?? 0)
  if (state === lastPages) localStorage.setItem(key, raw)
  else {
    const first = shrink ? pageKey() : key
    const old = shrink ? lastPages : previous
    const written = shrink ? state : raw
    localStorage.setItem(first, written)
    try {
      localStorage.setItem(shrink ? key : pageKey(), shrink ? raw : state)
    } catch (err) {
      if (localStorage.getItem(first) === written) {
        if (old === null) localStorage.removeItem(first)
        else localStorage.setItem(first, old)
      }
      throw err
    }
    lastPages = state
  }
  last = raw
  if (key !== primary) refreshRecent()
  return true
}
window.addEventListener('storage', (e) => {
  if (e.key?.startsWith(archive) || e.key?.startsWith(secondary) || e.key?.startsWith(pageKey(secondary)))
    refreshRecent()
})
