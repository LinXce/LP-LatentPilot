import { shallowRef, watch } from 'vue'

export type ExitGateMessage = `close-${'wait' | 'check' | 'cancel'}:${string}`
export const exitStage = shallowRef<'checking' | 'waiting'>()
export const lockedDialogs = shallowRef(0)
let cancel: (() => void) | undefined
export function cancelExitWait() {
  cancel?.()
}

// The serial belongs to one native WM_CLOSE. The renderer can delay or
// cancel a read, never approve a shutdown or supply its own task list.
export function createExitGate(post: (message: ExitGateMessage) => void, blocked: () => boolean) {
  let current = ''
  let stop: (() => void) | undefined
  function clear() {
    stop?.()
    stop = cancel = undefined
    exitStage.value = undefined
  }
  function reset() {
    clear()
    current = ''
  }
  function read() {
    clear()
    exitStage.value = 'checking'
    post(`close-check:${current}`)
  }
  function defer(id: string) {
    if (current !== id || !blocked()) return false
    if (exitStage.value === 'waiting') return true
    exitStage.value = 'waiting'
    post(`close-wait:${id}`)
    cancel = () => {
      reset()
      post(`close-cancel:${id}`)
    }
    stop = watch(
      blocked,
      (busy) => {
        if (!busy && current === id && exitStage.value === 'waiting') read()
      },
      { flush: 'post' },
    )
    return true
  }
  function receive(data: unknown) {
    if (typeof data !== 'string') return false
    if (current && data === `dismiss-close:${current}`) reset()
    if (!data.startsWith('check-exit:')) return false
    const id = data.slice('check-exit:'.length)
    if (!/^[1-9]\d{0,9}$/.test(id) || Number(id) > 4294967295 || current === id) return true
    reset()
    current = id
    if (!defer(id)) read()
    return true
  }
  function acknowledged(id: string) {
    if (current === id) clear()
  }
  return { receive, acknowledged, defer, reset }
}
