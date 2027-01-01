import { branchIndex } from './branches'
import { fit, resizedView } from './visual'
import { encodePages, makePage, modified, type Page, type Binding } from './pages'
import { computed, ref, shallowRef, watch } from 'vue'
import {
  blank,
  connect,
  edgeKey,
  id,
  newBlock,
  node,
  offline,
  restoreEdge,
  selection,
  upstream,
} from './graph'
import type { Block, Link, Params, Pin, Point, View, Workflow } from './types'
import { notify, snapshot, specs } from '../client'
import { archiveDraft, persistDraft, restorableDraft, restore } from './storage'
import { draftFilesAvailable, queueDraft } from './draftFiles'
import { exchange } from './documents'
import { parkHistory, resumeHistory } from './trayHistory'
import { makePart, parts } from './modules'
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
export const focus = shallowRef<{ id?: string; fit?: boolean; field?: string }>({})
export const library = ref(innerWidth >= 1160),
  inspector = ref(innerWidth >= 900),
  parameterMode = ref(false),
  drawer = ref(false)
let undoStack = activePage.value.undo,
  redoStack = activePage.value.redo,
  pagesChanged = false
let timer = 0,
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
  } catch {
    saved.value = false
    notify('页签草稿未能完整缓存，请保存工作流或导出文件')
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
window.addEventListener('pagehide', persist)
export function saveBeforeNavigation() {
  if (readonly.value) return false
  if (pages.value.some((page) => page.saving)) {
    notify('工作流正在保存，请稍后再切换')
    return false
  }
  persist()
  if (saved.value && restorableDraft()) return true
  notify('当前页签无法在返回时自动恢复。请先保存工作流或导出文件。')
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
      undoStack,
      redoStack,
      {
        selected: selected.value,
        edge: selectionEdge.value,
        library: library.value,
        inspector: inspector.value,
        parameterMode: parameterMode.value,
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
    notify('请先选择两个或更多节点')
    return
  }
  edit({ nodes: doc.value.nodes.map((n) => (picked.has(n.id) ? { ...n, group } : n)) })
}
function historyFlags() {
  canUndo.value = undoStack.length > 0
  canRedo.value = redoStack.length > 0
  const { byId } = branchIndex(doc.value)
  selected.value = selected.value.filter((k) => byId.has(k))
}
export const restoredSession = resumeHistory(doc.value, undoStack, redoStack, pages.value)
if (restoredSession) {
  selected.value = restoredSession.selected
  selectionEdge.value = restoreEdge(doc.value, restoredSession.edge)
  library.value = restoredSession.library && innerWidth >= 900
  inspector.value = restoredSession.inspector && innerWidth >= 900
  parameterMode.value = restoredSession.parameterMode === true
  historyFlags()
}
export function edit(change: Partial<Workflow>) {
  if (readonly.value) return false
  if ((change.nodes?.length ?? 0) > 1000 || (change.edges?.length ?? 0) > 4000) {
    notify('工作流超出 1000 个节点或 4000 条连接')
    return false
  }
  undoStack.push(doc.value)
  if (undoStack.length > 70) undoStack.shift()
  redoStack.length = 0
  const next = { ...doc.value, ...change, revision: doc.value.revision + 1 }
  if (!next.nodes.some((n) => n.kind === 'train' && n.id === next.target)) {
    const targets = next.nodes.filter((n) => n.kind === 'train')
    next.target = targets.length === 1 ? targets[0].id : ''
  }
  doc.value = next
  historyFlags()
  return true
}
export function undo(back = true) {
  if (readonly.value) return
  const from = back ? undoStack : redoStack,
    to = back ? redoStack : undoStack
  const next = from.pop()
  if (!next) return
  to.push(doc.value)
  doc.value = { ...next, id: doc.value.id, revision: doc.value.revision + 1 }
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

export function switchPage(page: Page) {
  if (readonly.value || activePage.value === page || !pages.value.includes(page)) return
  activePage.value.flow = draft()
  activePage.value = page
  undoStack = page.undo
  redoStack = page.redo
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
        return '本机已有新版，已保留未保存的页签。可另存为副本，或关闭此页后重新打开。'
      return '已切换到「' + found.flow.name + '」'
    }
  }
  const page = makePage(
    w,
    binding,
    !binding && (w.nodes.length > 0 || w.name !== '未命名工作流' || w.revision > 1),
  )
  if (!found) archiveDraft(draft(), activePage.value.key)
  pages.value = found ? pages.value.map((p) => (p === found ? page : p)) : [...pages.value, page]
  switchPage(page)
  return '已打开「' + w.name + '」'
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
  page.binding = { id: binding.id, revision: binding.revision }
  // Giving a new document its permanent name must not make the next undo
  // revert to the template name or to the id of the original copy.
  if (page.flow.id !== stored.id || oldName !== stored.name) {
    for (const stack of [page.undo, page.redo]) {
      for (const [index, w] of stack.entries())
        stack[index] = { ...w, id: stored.id, name: w.name === oldName ? stored.name : w.name }
    }
  }
  const next = {
    ...page.flow,
    name: page.flow.name === oldName ? stored.name : page.flow.name,
    id: stored.id,
    engine: stored.engine,
    canvas: stored.canvas,
  }
  page.flow = next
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
export function jump(key: string, field = '') {
  select(key)
  focus.value = { id: key, field }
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
export function add(kind: string, at: Point, origin?: Pin) {
  if (readonly.value) return
  const spec = specs.value[kind]
  if (!spec) return
  const position = { x: Math.round(at.x), y: Math.round(at.y) }
  while (doc.value.nodes.some((n) => Math.abs(n.x - position.x) < 22 && Math.abs(n.y - position.y) < 22)) {
    position.x += 30
    position.y += 36
  }
  const host =
    origin?.side === 'in' && spec.module && origin.id === kind ? node(doc.value, origin.node) : undefined
  const slot = host && parts(doc.value, host, specs.value).find((p) => p.kind === kind)
  if (slot?.invalid) {
    notify('请先检查该组件的现有连线')
    return
  }
  const block =
    host && slot
      ? makePart(slot.source ?? host, kind, slot.fields, position.x, position.y)
      : newBlock(kind, position.x, position.y, kind === 'value' ? { 'training.batch_size': 1 } : {})
  const next = { ...doc.value, nodes: [...doc.value.nodes, block] }
  if (origin) {
    const side = origin.side === 'in' ? 'out' : 'in'
    const sockets = side === 'out' ? spec.outputs : spec.inputs
    for (const p of sockets) {
      try {
        next.edges = connect(next, origin, { node: block.id, id: p.id, side }, specs.value)
        break
      } catch {
        continue
      }
    }
    if (next.edges === doc.value.edges) {
      notify('未找到对应端口')
      return
    }
  }
  if (edit(next)) {
    select(block.id)
    if (slot?.source) notify('已从原组件复制参数并切换连接，按 Ctrl Z 可撤销')
    return block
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
          ? '已更换保存节点，按 Ctrl Z 可撤销'
          : '已替换原来的输入连接，按 Ctrl Z 可撤销',
      )
    else if (fields?.some((k) => k in host.params)) notify('已改用组件参数，断开连线可恢复本地草稿')
  } catch (e) {
    notify(e)
  }
}
export function remove() {
  if (selectionEdge.value) {
    edit({ edges: doc.value.edges.filter((e) => edgeKey(e) !== selectionEdge.value) })
    selectionEdge.value = ''
    return
  }
  const ids = new Set(selected.value)
  if (!ids.size) return
  edit({
    nodes: doc.value.nodes.filter((n) => !ids.has(n.id)),
    edges: doc.value.edges.filter((e) => !ids.has(e.target) && !ids.has(e.source)),
  })
}
let clip: { nodes: Block[]; edges: Link[] } | undefined
export function copy() {
  const ids = new Set(selected.value)
  clip = {
    nodes: doc.value.nodes.filter((n) => ids.has(n.id)),
    edges: doc.value.edges.filter((e) => ids.has(e.source) && ids.has(e.target)),
  }
}
export function paste(offset = { x: 42, y: 50 }) {
  if (!clip?.nodes.length || readonly.value) return
  const keys = new Map(clip.nodes.map((n) => [n.id, id()]))
  if (doc.value.nodes.length + keys.size > 1000 || doc.value.edges.length + clip.edges.length > 4000) {
    notify('复制后会超出画布容量')
    return
  }
  const groups = new Map<string, string>()
  const extra = clip.nodes.map((n) => {
    const next = { ...n, id: keys.get(n.id)!, x: n.x + offset.x, y: n.y + offset.y }
    if (n.group) {
      if (!groups.has(n.group)) groups.set(n.group, id())
      next.group = groups.get(n.group)
    }
    if (n.subset_keys)
      next.subset_keys = Object.fromEntries(
        Object.entries(n.subset_keys).map(([k, v]) => [keys.get(k) ?? k, v]),
      )
    return next
  })
  const links = clip.edges.map((e) => ({ ...e, source: keys.get(e.source)!, target: keys.get(e.target)! }))
  edit({ nodes: [...doc.value.nodes, ...extra], edges: [...doc.value.edges, ...links] })
  selected.value = extra.map((n) => n.id)
  copy()
}
export function download(filename: string, content: string) {
  const url = URL.createObjectURL(new Blob([content], { type: 'text/plain;charset=utf-8' }))
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 5000)
}
export function exportWorkflow() {
  persist()
  const w = exchange(draft(), snapshot.value.capabilities.engine_version)
  download(w.name + '.lpflow.json', JSON.stringify(w, null, 2))
}
