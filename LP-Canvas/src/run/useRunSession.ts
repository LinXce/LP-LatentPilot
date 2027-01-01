import { onBeforeUnmount, onMounted, ref } from 'vue'
import { notify, online, snapshot } from '../client'
import { connectDesktop, showLightMonitor } from '../desktop'
import { lockedDialogs } from '../exitGate'
import {
  current,
  doc,
  inspector,
  pages,
  readonly,
  restoredSession,
  saveBeforeClose,
  saveBeforeNavigation,
  saveToTray,
} from '../flow/editor'
import { forgetParkedHistory } from '../flow/trayHistory'
import { tx } from '../i18n/core.ts'
import { pageBusy } from '../library/state'
import { loadingGraph } from './history'
import { monitor } from './monitor'
import { isObserver } from './observers'
import { actionPending, editorVisible, panel, runTabs, tab } from './state'
import { busy, pending } from './submission'

// One subscription and one desktop bridge for the whole editor session.
// Closing or covering the queue must never detach the host or hide its prompts.
export function useRunSession() {
  const switching = ref(false)

  function openMonitor() {
    if (switching.value) return
    if (pages.value.some((p) => p.undo.length || p.redo.length)) {
      switching.value = true
      return
    }
    if (saveBeforeNavigation()) showLightMonitor()
  }
  function confirmMonitor() {
    if (!switching.value) return
    switching.value = false
    if (saveBeforeNavigation()) showLightMonitor()
  }

  function changingPage() {
    return (
      busy.value ||
      actionPending.value ||
      pageBusy.value ||
      loadingGraph.value ||
      switching.value ||
      !!document.querySelector('dialog[open]')
    )
  }
  function requestedMonitor() {
    // A second launch can arrive before the first catalog fetch. The launcher
    // independently verifies the service in this case.
    if (
      readonly.value ||
      changingPage() ||
      (online.value && !snapshot.value.capabilities.features.includes('monitor'))
    )
      return
    if (editorVisible.value) panel.value = true
    openMonitor()
  }
  function park() {
    return !changingPage() && !pending.value && saveToTray(panel.value, tab.value)
  }
  function blockClose(legacy?: boolean) {
    if (
      !busy.value &&
      !actionPending.value &&
      !pageBusy.value &&
      !pages.value.some((page) => page.saving) &&
      !lockedDialogs.value
    )
      return false
    if (legacy) notify(tx('操作正在提交，请稍后再关闭窗口'))
    return true
  }

  let stop: (() => void) | undefined
  let disconnect: (() => void) | undefined
  onMounted(() => {
    if (restoredSession) {
      panel.value = restoredSession.panel
      if (runTabs.includes(restoredSession.tab)) tab.value = restoredSession.tab
    }
    stop = monitor({
      workflowId: () => doc.value.id,
      hasObservers: () => doc.value.nodes.some(isObserver),
      showLabels: () => inspector.value && !readonly.value && current.value?.kind === 'train',
    })
    disconnect = connectDesktop(saveBeforeClose, requestedMonitor, park, forgetParkedHistory, blockClose)
  })
  onBeforeUnmount(() => {
    stop?.()
    disconnect?.()
  })
  return { switching, openMonitor, confirmMonitor }
}
