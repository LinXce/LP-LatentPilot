import { onBeforeUnmount, onMounted, type Ref } from 'vue'
import {
  copy,
  doc,
  groupSelection,
  parameterMode,
  paste,
  readonly,
  remove,
  selected,
  selectionEdge,
  undo,
} from '../flow/editor'
import { pageBusy } from '../library/state'
import { saveWorkflow } from '../library/workflowSave'
import { toast } from '../notifications'
import { expanded } from '../run/state'
import { startOpen } from './setup'

type WorkspaceKeys = {
  board: Readonly<Ref<{ cancel(): void; fitAll(): void; menu(): void } | undefined>>
  pageTitle: Readonly<Ref<string>>
  showCanvas: () => void
  showSettings: () => void
  back: () => void
}
const inputSelector = 'input,textarea,select,[contenteditable]'
const modalOpen = () => document.querySelector('dialog[open]')

// Save runs during capture so a focused editor can commit before the snapshot.
// Other shortcuts run after inner controls have had the chance to consume them.
export function useWorkspaceKeys({ board, pageTitle, showCanvas, showSettings, back }: WorkspaceKeys) {
  function saveKey(e: KeyboardEvent) {
    if (!(e.ctrlKey || e.metaKey) || e.altKey || e.key.toLowerCase() !== 's') return
    e.preventDefault()
    if (e.repeat || e.isComposing || modalOpen() || pageTitle.value || readonly.value) return
    // The tab menu can target a different page from the visible editor.
    if (e.target instanceof Element && e.target.closest('.file-menu, .workflow-page-menu')) return
    // Commit the currently focused number, prompt or inline name before capture.
    if (e.target instanceof HTMLElement && e.target.matches(inputSelector)) e.target.blur()
    void saveWorkflow(e.shiftKey)
  }
  function keydown(e: KeyboardEvent) {
    // A dialog button can disappear after a successful action. A key arriving
    // before focus is restored must not edit the background graph.
    if (e.target === document.body && modalOpen()) return
    if (e.isComposing || e.defaultPrevented || e.target instanceof HTMLOptionElement) return
    const target = e.target instanceof Element ? e.target : undefined
    const mod = e.metaKey || e.ctrlKey
    const k = e.key.toLowerCase()
    if (mod && !e.altKey && !e.shiftKey && k === 'o') {
      e.preventDefault()
      if (!readonly.value && !pageBusy.value && !modalOpen()) startOpen.value = 'local'
      return
    }
    if (mod && e.key === ',') {
      e.preventDefault()
      if (!modalOpen()) showSettings()
      return
    }
    if (pageTitle.value) {
      if (e.key === 'Escape' && !modalOpen()) void back()
      return
    }
    if (expanded.value || target?.closest('.run-panel')) {
      if (e.key === 'Escape' && !target?.closest('input,textarea,select')) expanded.value = false
      return
    }
    if (e.key === 'Escape') {
      if (parameterMode.value) {
        if (!target?.closest(inputSelector)) showCanvas()
        return
      }
      board.value?.cancel()
      toast.value = ''
      return
    }
    if (target?.closest(inputSelector)) return
    // A native selection (for example a log line) must keep the browser's copy action.
    if (mod && k === 'c' && window.getSelection()?.isCollapsed === false) return
    if (mod && k === 'z') undo(!e.shiftKey)
    else if (mod && k === 'y') undo(false)
    else if (parameterMode.value) return
    else if (mod && k === 'c') copy()
    else if (mod && k === 'v') paste()
    else if (mod && k === 'd') {
      copy()
      paste()
    } else if (mod && k === 'g') groupSelection(e.shiftKey)
    else if (mod && k === 'a') {
      selectionEdge.value = ''
      selected.value = doc.value.nodes.map((n) => n.id)
    } else if (k === 'delete' || k === 'backspace') {
      // Workflow tabs own Delete. Backspace on a tab or toolbar must not
      // remove the graph selection left over from editing the canvas.
      if (e.target !== document.body && !target?.matches('.stage, .stage [data-node], .stage [data-edge]'))
        return
      remove()
    } else if (!mod && k === 'f') board.value?.fitAll()
    else if (e.key === ' ' && !mod && !target?.closest('button')) board.value?.menu()
    else return
    e.preventDefault()
  }

  onMounted(() => {
    window.addEventListener('keydown', saveKey, true)
    window.addEventListener('keydown', keydown)
  })
  onBeforeUnmount(() => {
    window.removeEventListener('keydown', saveKey, true)
    window.removeEventListener('keydown', keydown)
  })
}
