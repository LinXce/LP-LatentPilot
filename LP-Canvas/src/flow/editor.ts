import { tx } from '../i18n/core.ts'
import { branchIndex } from './branches'
import { fit, resizedView } from './visual'
import { encodePages, makePage, modified, type Page, type Binding } from './pages'
import { bindHistory, recordEdit, stepHistory } from './pageHistory'
import { computed, ref, shallowRef, watch } from 'vue'
import { blank, connect, id, node, offline, restoreEdge, selection, upstream } from './graph'
import { duplicateFragment, planAddition, removal, selectedFragment, type Fragment } from './graphEdits'
import type { Block, Params, Pin, Point, View, Workflow } from './types'
import { notify, snapshot, specs } from '../client'
import { archiveDraft, persistDraft, restorableDraft, restore } from './storage'
import { draftFilesAvailable, queueDraft } from './draftFiles'
import { finishDraftInput } from './draftInput'
import { forExport } from './workflowTransfer'
import { graphLimits } from './workflowSize'
import { parkHistory, resumeHistory } from './trayHistory'
const restored = restore()
export const pages = shallowRef(restored.pages)
export const activePage = shallowRef(restored.active)
export const doc = shallowRef(activePage.value.flow)
export const selected = shallowRef<string[]>(activePage.value.selected)
export const current = computed(() => node(doc.value, selected.value.at(-1) ?? ''))
export const choice = computed(() => selection(doc.value, current.value))
export const catalog = computed(
  () =>
    snapshot.value.catalogs[choice.value.join('/')] ??
    offline.catalogs[choice.value.join('/')] ??
    Object.values(snapshot.value.catalogs)[0],
)
export const active = computed(() => upstream(doc.value))
export const viewport = shallowRef({ w: innerWidth, h: innerHeight })
export const view = shallowRef<View>(doc.value.view ?? { x: 0, y: 0, zoom: 1 })
export const selectionEdge = ref(activePage.value.edge)
export const canUndo = ref(false),
  canRedo = ref(false),
  saved = ref(true),
  readonly = ref(false)
export const focus = shallowRef<{ id?: string; fit?: boolean; field?: string; details?: boolean }>({})
export type EditorView = 'canvas' | 'simple' | 'panel'
export const editorView = ref<EditorView>('canvas')
export const parameterMode = computed(() => editorView.value !== 'canvas')
export const returnToEditor = computed(() =>
  editorView.value === 'simple'
    ? tx('返回简洁配置')
    : parameterMode.value
      ? tx('返回训练面板')
      : tx('返回画布'),
)
export const library = ref(innerWidth >= 1160),
  inspector = ref(innerWidth >= 900),
  drawer = ref(false)
let pagesChanged = false,
  timer = 0,
  edited = false
export const draft = () => ({ ...doc.value, view: view.value, viewport: viewport.value })
function persist() {
  // An explicit save supersedes the queued debounce, including its failure notification.
  clearTimeout(timer)
  if (readonly.value || saved.value) return
  try {
    const page = activePage.value
    page.selected = selected.value
    page.edge = selectionEdge.value
    const current = draft()
    saved.value = persistDraft(current, edited, () => encodePages(pages.value, page), pagesChanged)
    if (edited && modified(page) && restorableDraft()) queueDraft(page.key, current)
    if (saved.value) edited = pagesChanged = false
  } catch (error) {
    saved.value = false
    notify(error instanceof RangeError ? error.message : tx('页签草稿未能完整缓存，请保存工作流或导出文件'))
  }
}
watch(
  [doc, view],
  ([next], [prev]) => {
    if (readonly.value) return
    if (next !== prev) {
      const page = activePage.value
      const before = modified(page)
      page.flow = next
      if (before !== modified(page)) pagesChanged = true
      edited = true
    }
    saved.value = false
    clearTimeout(timer)
    timer = window.setTimeout(persist, 360)
  },
  { flush: 'sync' },
)
watch(
  [selected, selectionEdge],
  () => {
    if (readonly.value) return
    activePage.value.selected = selected.value
    activePage.value.edge = selectionEdge.value
  },
  { flush: 'sync' },
)
watch(draftFilesAvailable, (connected) => {
  if (connected && !readonly.value && restorableDraft()) {
    for (const page of pages.value) {
      if (modified(page)) queueDraft(page.key, page === activePage.value ? draft() : page.flow)
    }
  }
})
window.addEventListener('pagehide', () => {
  // Chromium can navigate with a focused input before dispatching change.
  finishDraftInput()
  persist()
})
export function saveBeforeNavigation() {
  if (readonly.value) return false
  if (pages.value.some((page) => page.saving)) {
    notify(tx('工作流正在保存，请稍后再切换'))
    return false
  }
  finishDraftInput()
  persist()
  if (saved.value && restorableDraft()) return true
  notify(tx('当前页签无法在返回时自动恢复。请先保存工作流或导出文件。'))
  return false
}
export const inspecting = ref('')
let prior: { w: Workflow; selected: string[]; edge: string; saved: boolean } | undefined
export function saveToTray(panel: boolean, tab: string) {
  if (readonly.value || pages.value.some((page) => page.saving) || !restorableDraft()) return false
  // Even a brand new, untouched default graph needs a stable id on reload.
  saved.value = false
  persist()
  return (
    saved.value &&
    restorableDraft() &&
    parkHistory(
      doc.value,
      activePage.value.undo,
      activePage.value.redo,
      {
        selected: selected.value,
        edge: selectionEdge.value,
        library: library.value,
        inspector: inspector.value,
        parameterMode: parameterMode.value,
        editorView: editorView.value,
        panel,
        tab,
      },
      pages.value,
    )
  )
}
export function saveBeforeClose() {
  if (pages.value.some((page) => page.saving)) return false
  if (readonly.value) return prior?.saved === true
  persist()
  return saved.value
}
export function readSnapshot(w: Workflow, run: string) {
  if (!readonly.value) {
    persist()
    prior = { w: draft(), selected: selected.value, edge: selectionEdge.value, saved: saved.value }
  }
  readonly.value = true
  inspecting.value = run
  doc.value = w
  selected.value = [w.target]
  selectionEdge.value = ''
  focus.value = { fit: true }
}
export function leaveSnapshot() {
  if (!prior) return
  doc.value = prior.w
  selected.value = prior.selected
  selectionEdge.value = prior.edge
  view.value = restoredView(prior.w, viewport.value)
  saved.value = prior.saved
  inspecting.value = ''
  readonly.value = false
  prior = undefined
  if (!saved.value) persist()
}
export function groupSelection(remove = false) {
  if (readonly.value) return
  const group = remove ? undefined : id()
  const picked = new Set(selected.value)
  if (!remove && picked.size < 2) {
    notify(tx('请先选择两个或更多节点'))
    return
  }
  edit({ nodes: doc.value.nodes.map((n) => (picked.has(n.id) ? { ...n, group, bundle: undefined } : n)) })
}
function historyFlags() {
  const page = activePage.value
  canUndo.value = page.undo.length > 0
  canRedo.value = page.redo.length > 0
  const { byId } = branchIndex(doc.value)
  selected.value = selected.value.filter((k) => byId.has(k))
  if (selectionEdge.value) selectionEdge.value = restoreEdge(doc.value, selectionEdge.value)
  const rejected = page.rejected
  for (const [id, issue] of rejected) {
    const node = byId.get(issue.node)
    if (!node || node.params[issue.key] !== issue.previous) rejected.delete(id)
  }
}
export const restoredSession = resumeHistory(
  doc.value,
  activePage.value.undo,
  activePage.value.redo,
  pages.value,
)
if (restoredSession) {
  selected.value = restoredSession.selected
  selectionEdge.value = restoreEdge(doc.value, restoredSession.edge)
  library.value = restoredSession.library && innerWidth >= 900
  inspector.value = restoredSession.inspector && innerWidth >= 900
  editorView.value =
    restoredSession.editorView === 'simple'
      ? 'simple'
      : restoredSession.parameterMode === true
        ? 'panel'
        : 'canvas'
  historyFlags()
}
export function edit(change: Partial<Workflow>) {
  if (readonly.value) return false
  const next = recordEdit(activePage.value, doc.value, change)
  if (!next) {
    notify(tx('工作流超出 {0} 个节点或 {1} 条连接', graphLimits.nodes, graphLimits.edges))
    return false
  }
  doc.value = next
  historyFlags()
  return true
}
export function undo(back = true) {
  if (readonly.value) return
  const next = stepHistory(activePage.value, doc.value, back)
  if (!next) return
  doc.value = next
  historyFlags()
}
export function restoredView(w: Workflow, size: { w: number; h: number }) {
  const v = w.view!,
    old = w.viewport
  if (!old || ![old.w, old.h].every((t) => Number.isFinite(t) && t > 0 && t < 1e5)) return v
  return resizedView(w.nodes, v, old, size)
}
function rememberPages() {
  if (readonly.value && prior) prior.saved = false
  pagesChanged = edited = true
  saved.value = false
  persist()
}

export function switchPage(page: Page, archivePrevious = false) {
  if (readonly.value || activePage.value === page || !pages.value.includes(page)) return
  finishDraftInput()
  const leaving = activePage.value
  leaving.flow = draft()
  if (pages.value.includes(leaving) && restorableDraft()) {
    if (archivePrevious) archiveDraft(leaving.flow, leaving.key)
    else if (edited && modified(leaving)) queueDraft(leaving.key, leaving.flow)
  }
  activePage.value = page
  const w = page.flow
  doc.value = w
  const edge = page.edge
  selected.value = page.selected
  selectionEdge.value = edge
  view.value = w.view ? restoredView(w, viewport.value) : fit(w.nodes, viewport.value.w, viewport.value.h)
  focus.value = w.view ? {} : { fit: true }
  historyFlags()
  rememberPages()
}

export function openPage(w: Workflow, binding?: Binding) {
  if (readonly.value) return
  const found = binding && pages.value.find((page) => page.binding?.id === binding.id)
  if (found) {
    if (found.binding!.revision >= binding.revision || modified(found) || found.saving) {
      switchPage(found)
      if (found.binding!.revision < binding.revision)
        return tx('本机已有新版，已保留未保存的页签。可另存为副本，或关闭此页后重新打开。')
      return tx('已切换到「{0}」', found.flow.name)
    }
  }
  const page = makePage(
    w,
    binding,
    !binding &&
      (w.nodes.length > 0 || !['未命名工作流', 'Untitled workflow'].includes(w.name) || w.revision > 1),
  )
  pages.value = found ? pages.value.map((p) => (p === found ? page : p)) : [...pages.value, page]
  switchPage(page, !found)
  return tx('已打开「{0}」', w.name)
}

export function closePage(page: Page) {
  if (readonly.value || page.saving) return
  const index = pages.value.indexOf(page)
  if (index < 0) return
  const remaining = pages.value.filter((p) => p !== page)
  if (!remaining.length) remaining.push(makePage(blank()))
  pages.value = remaining
  if (activePage.value === page) switchPage(remaining[Math.min(index, remaining.length - 1)])
  else rememberPages()
}

export function pageDraft(page: Page) {
  const w = page === activePage.value && !readonly.value ? draft() : page.flow
  return {
    ...w,
    canvas: __CANVAS_VERSION__,
    engine: w.engine || snapshot.value.capabilities.engine_version,
  }
}

// A response may arrive after another edit, after switching pages, or while
// viewing a run. Only the exact submitted content becomes the saved baseline.
export function markSaved(page: Page, before: Workflow, binding: Binding, stored: Workflow) {
  if (!pages.value.includes(page)) return
  page.baseline = stored
  setPageIdentity(page, before.name, binding, stored)
}

function setPageIdentity(page: Page, oldName: string, binding: Binding, stored: Workflow) {
  const next = bindHistory(page, oldName, binding, stored)
  if (page === activePage.value) {
    if (!readonly.value) doc.value = next
    else if (prior) {
      prior.w = { ...prior.w, name: next.name, id: next.id, engine: next.engine, canvas: next.canvas }
      prior.saved = false
    }
  }
  rememberPages()
}

export function libraryRenamed(before: Binding & { name: string }, after: Binding & { name: string }) {
  const page = pages.value.find((p) => p.binding?.id === before.id)
  if (!page || page.binding?.revision !== before.revision) return
  if (page.baseline) page.baseline = { ...page.baseline, name: after.name }
  setPageIdentity(page, before.name, after, { ...page.flow, name: after.name })
}

export function libraryRemoved(key: string) {
  const page = pages.value.find((p) => p.binding?.id === key)
  if (!page) return
  page.binding = undefined
  page.baseline = undefined
  rememberPages()
}

export function select(key: string, multi = false) {
  selectionEdge.value = ''
  const ids = selected.value
  selected.value = !key
    ? []
    : multi
      ? ids.includes(key)
        ? ids.filter((k) => k !== key)
        : [...ids, key]
      : [key]
}
export function jump(key: string, field = '', details = false) {
  select(key)
  focus.value = { id: key, field, details }
  inspector.value = true
  if (innerWidth < 900) library.value = false
}
export function patch(key: string, change: Partial<Block>) {
  edit({ nodes: doc.value.nodes.map((n) => (n.id === key ? { ...n, ...change } : n)) })
}
export function updateParams(key: string, change: Params) {
  const n = node(doc.value, key)
  if (n) patch(key, { params: { ...n.params, ...change } })
}
export function add(kind: string, at: Point, origin?: Pin, visible = doc.value.nodes) {
  if (readonly.value) return
  const result = planAddition(doc.value, kind, at, snapshot.value.capabilities, origin, visible)
  if (!result) return
  if ('error' in result) {
    notify(result.error)
    return
  }
  if (edit(result.flow)) {
    select(result.block.id)
    if (result.copied) notify(tx('已从原组件复制参数并切换连接，按 Ctrl Z 可撤销'))
    return result.block
  }
}
export function wire(a: Pin, b: Pin) {
  try {
    const edges = connect(doc.value, a, b, specs.value)
    const replaced = edges.length === doc.value.edges.length
    const input = edges.at(-1)!
    const host = node(doc.value, input.target)!
    const fields = specs.value[input.port]?.module?.fields
    if (!edit({ edges })) return
    if (replaced)
      notify(
        input.port === 'output'
          ? tx('已更换保存节点，按 Ctrl Z 可撤销')
          : tx('已替换原来的输入连接，按 Ctrl Z 可撤销'),
      )
    else if (fields?.some((k) => k in host.params)) notify(tx('已改用组件参数，断开连线可恢复本地草稿'))
  } catch (e) {
    notify(e)
  }
}
export function remove() {
  const edge = selectionEdge.value
  const change = removal(doc.value, selected.value, edge)
  if (change) edit(change)
  if (edge) selectionEdge.value = ''
}
let clip: Fragment | undefined
export function copy() {
  clip = selectedFragment(doc.value, selected.value)
}
export function paste(offset = { x: 42, y: 50 }) {
  if (!clip?.nodes.length || readonly.value) return
  if (insertFragment(clip, offset)) copy()
}
export function insertFragment(clip: Fragment, offset: Point) {
  if (!clip.nodes.length || readonly.value) return false
  const result = duplicateFragment(doc.value, clip, offset)
  if (!result) {
    notify(tx('复制后会超出画布容量'))
    return
  }
  if (!edit({ nodes: result.nodes, edges: result.edges })) return false
  selectionEdge.value = ''
  selected.value = result.selected
  return true
}
export const exportText = shallowRef<{ filename: string; content: string }>()
type SavePicker = (opts: {
  suggestedName: string
}) => Promise<{ createWritable(): Promise<WritableStream<string>> }>
export async function saveText(filename: string, content: string) {
  const host = window as Window & { showSaveFilePicker?: SavePicker }
  const suggestedName = filename.replace(/[\\/:*?"<>|]/g, '_')
  if (host.showSaveFilePicker) {
    try {
      const handle = await host.showSaveFilePicker({ suggestedName })
      const stream = await handle.createWritable()
      const writer = stream.getWriter()
      try {
        await writer.write(content)
        await writer.close()
      } catch (e) {
        await writer.abort().catch(() => {})
        throw e
      }
      return
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return
    }
  }
  // The embedded WebView may disallow file pickers. Never silently place files in Downloads.
  exportText.value = { filename: suggestedName, content }
}
export async function exportWorkflow(machine = false) {
  persist()
  try {
    const copy = await forExport(draft(), machine)
    await saveText(copy.name + (machine ? '.local.lpflow.json' : '.lpflow.json'), copy.text)
  } catch (error) {
    notify(error instanceof Error ? error.message : tx('工作流导出失败'))
  }
}
