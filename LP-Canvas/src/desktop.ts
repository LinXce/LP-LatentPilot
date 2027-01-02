import type { Locale } from './i18n/core.ts'
import type { Design } from './design.ts'
import { nextTick, ref, shallowRef } from 'vue'
import { createExitGate, type ExitGateMessage } from './exitGate.ts'

// The native shell has no general command interface. Only these transitions
// cross the bridge. Normal tabs keep the existing lightweight HTML viewer.
type Edge = 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w' | 'nw'
type Frame = 'minimize' | 'maximize' | 'window-close' | 'drag-window' | `resize-${Edge}`
type Reply =
  | Frame
  | ExitGateMessage
  | UpdateRequest
  | `park-${'light' | 'dark'}:${string}`
  | 'ready'
  | 'close-ready'
  | 'close-blocked'
  | `close-${'shown' | 'ready' | 'blocked' | 'unsaved' | CloseAction}:${string}`
  | 'unsaved'
  | `appearance-${Design}-${'light' | 'dark'}`
  | `language-${'' | 'preview-'}${Locale}`
  | 'monitor-dark'
  | 'monitor-light'
type Listener = (event: MessageEvent<unknown>) => void
type Host = {
  addEventListener(type: 'message', listener: Listener): void
  removeEventListener(type: 'message', listener: Listener): void
  postMessage(value: Reply): void
}
function desktop() {
  if (typeof window === 'undefined') return
  return (window as Window & { chrome?: { webview?: Host } }).chrome?.webview
}
export type CloseAction = 'cancel' | 'tray' | 'shutdown' | 'detach'
type QueueState = 'active' | 'paused' | 'offline' | 'changed' | 'operation'
export type ClosePrompt = { id: string; running: number; queued: number; status: QueueState; names: string }
export const closePrompt = shallowRef<ClosePrompt>()
export const serviceClosing = ref<'idle' | 'busy'>()
export function readClosePrompt(data: unknown): ClosePrompt | undefined {
  if (typeof data !== 'string') return
  // A legacy "confirm-close" meant UI-only. Never reinterpret that as consent
  // to shut down a service, or accept task IDs/URLs from the renderer.
  const m =
    /^confirm-exit:([1-9]\d{0,9}):(\d{1,10}):(\d{1,10}):(active|paused|offline|changed|operation):([^\r\n\u2028\u2029]{0,256})$/.exec(
      data,
    )
  if (!m) return
  const [, id, total, waiting, status, names] = m
  const active = Number(total),
    queued = Number(waiting)
  if (active > 2147483647 || queued > active || Number(id) > 4294967295) return
  if (status === 'operation') {
    if (active || !names.trim() || names.length > 64) return
  } else if ((active === 0) !== (status === 'offline' || status === 'changed') || (!active && names)) return
  return { id, running: active - queued, queued, status: status as QueueState, names }
}
export function closeShown(id: string) {
  if (closePrompt.value?.id === id) desktop()?.postMessage(`close-shown:${id}`)
}
export async function decideClose(action: CloseAction) {
  const prompt = closePrompt.value
  if (!prompt) return
  const detached = prompt.status === 'changed' || prompt.status === 'offline'
  if (detached ? action !== 'cancel' && action !== 'detach' : action === 'detach') return
  closePrompt.value = undefined
  // Restore the original editor focus (possibly inside another dialog)
  // before the host commits the focused input or minimizes the canvas.
  await nextTick()
  desktop()?.postMessage(`close-${action}:${prompt.id}`)
}
export const isDesktop = Boolean(desktop())
export type UpdateRequest =
  | 'update-status'
  | 'update-local'
  | 'update-github'
  | `update-${'download' | 'stage' | 'restart'}:${string}`
export function requestUpdate(action: UpdateRequest) {
  desktop()?.postMessage(action)
}
export function onUpdate(listener: (json: string) => void) {
  const host = desktop()
  const receive: Listener = ({ data }) => {
    if (typeof data === 'string' && data.startsWith('update-reply:')) listener(data.slice(13))
  }
  host?.addEventListener('message', receive)
  return () => host?.removeEventListener('message', receive)
}
export const maximized = ref(false)
const manual = ref(false)
export function monitorLanguage(language: Locale, temporary: boolean) {
  desktop()?.postMessage(temporary ? `language-preview-${language}` : `language-${language}`)
}
export function monitorAppearance(design: Design, theme: 'light' | 'dark') {
  desktop()?.postMessage(`appearance-${design}-${theme}`)
}
export function frame(action: Frame) {
  desktop()?.postMessage(action)
}
export function drag(event: MouseEvent) {
  if (
    !manual.value ||
    event.button !== 0 ||
    !(event.target instanceof Element) ||
    event.target.closest('button,select,input,a,textarea,.pop,[role="button"]')
  )
    return
  frame(event.detail === 2 ? 'maximize' : 'drag-window')
}
export function showLightMonitor() {
  const host = desktop()
  if (host) {
    host.postMessage(document.documentElement.dataset.theme === 'dark' ? 'monitor-dark' : 'monitor-light')
  } else location.replace('./monitor.html')
}

export function connectDesktop(
  save: () => boolean,
  monitor: () => void,
  park?: () => boolean,
  cancelPark?: () => void,
  blockClose?: (legacy?: boolean) => boolean,
) {
  const host = desktop()
  if (!host) return
  const gate = createExitGate(
    (message) => host.postMessage(message),
    () => blockClose?.() ?? false,
  )
  let connected = true
  const receive: Listener = async ({ data }) => {
    if (data === 'service-close-failed') {
      gate.reset()
      serviceClosing.value = undefined
      return
    }
    if (data === 'service-closing:busy' || data === 'service-closing:idle') {
      gate.reset()
      closePrompt.value = undefined
      serviceClosing.value = data === 'service-closing:busy' ? 'busy' : 'idle'
      return
    }
    if (serviceClosing.value) return
    if (gate.receive(data)) return
    const prompt = readClosePrompt(data)
    if (prompt) {
      gate.acknowledged(prompt.id)
      if (!closePrompt.value) closePrompt.value = prompt
      return
    }
    if (closePrompt.value && data === `dismiss-close:${closePrompt.value.id}`) {
      closePrompt.value = undefined
      return
    }
    if (data === 'maximized' || data === 'restored') {
      maximized.value = data === 'maximized'
      cancelPark?.()
      return
    }
    if (data === 'manual-drag') {
      manual.value = true
      return
    }
    const request = typeof data === 'string' && /^park:[0-9]{1,10}$/.test(data) ? data.slice(5) : ''
    const saveId = typeof data === 'string' && /^save-exit:[1-9]\d{0,9}$/.test(data) ? data.slice(10) : ''
    if (Number(saveId) > 4294967295 || (data !== 'close' && data !== 'monitor' && !request && !saveId))
      return
    if (request && (document.querySelector('dialog[open]') || !document.hidden)) return
    // Commit changes bound to blur before serializing even the last keystroke.
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur()
    await nextTick()
    if (!connected || serviceClosing.value) return
    if (data === 'close' || saveId) {
      if (saveId && gate.defer(saveId)) return
      gate.acknowledged(saveId)
      // An older host cannot wait for a fresh queue read.
      if (blockClose?.(true)) {
        host.postMessage(saveId ? `close-blocked:${saveId}` : 'close-blocked')
        return
      }
      let saved = false
      try {
        saved = save() && !document.querySelector?.('dialog[open][data-unsaved]')
      } catch {
        // A storage failure must always go through the native discard prompt.
      }
      if (saveId) host.postMessage(saved ? `close-ready:${saveId}` : `close-unsaved:${saveId}`)
      else host.postMessage(saved ? 'close-ready' : 'unsaved')
    } else if (request) {
      if (!document.hidden || !park?.()) return
      const color = document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light'
      host.postMessage(`park-${color}:${request}`)
    } else monitor()
  }
  host.addEventListener('message', receive)
  host.postMessage('ready')
  return () => {
    connected = false
    gate.reset()
    closePrompt.value = undefined
    serviceClosing.value = undefined
    host.removeEventListener('message', receive)
  }
}
