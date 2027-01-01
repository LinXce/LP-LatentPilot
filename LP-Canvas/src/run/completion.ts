import { tx } from '../i18n/core.ts'
// Shared by the canvas and the small monitor. Keep this free of Vue and the editor.
import { api } from '../http'
import { statuses, type Run } from './protocol'

export type NoticeMode = 'off' | 'sound' | 'system'
export type Notices = {
  cursor: number
  items: (Pick<Run, 'id' | 'name' | 'status'> & { cursor: number })[]
}
const key = 'lp.canvas.training-notices'
const cursorKey = key + '.cursor'
let fallback: NoticeMode = 'off'
let localCursor = -1
export function noticeMode(): NoticeMode {
  try {
    const v = localStorage.getItem(key)
    return v === 'sound' || v === 'system' ? v : 'off'
  } catch {
    return fallback
  }
}
function cursor() {
  try {
    const saved = sessionStorage.getItem(cursorKey)
    if (saved != null && /^\d+$/.test(saved) && Number.isSafeInteger(Number(saved))) return Number(saved)
  } catch {
    /* No storage in private contexts. */
  }
  return localCursor
}
function saveCursor(n: number) {
  localCursor = n
  try {
    sessionStorage.setItem(cursorKey, String(n))
  } catch {
    /* memory only */
  }
}
export function noticeQuery() {
  return noticeMode() === 'off' ? '' : '&notices=' + cursor()
}
async function playCue() {
  if (typeof AudioContext === 'undefined') throw Error(tx('此窗口不支持提示音'))
  const audio = new AudioContext()
  try {
    if (audio.state === 'suspended') {
      await Promise.race([
        audio.resume(),
        new Promise((_, reject) => setTimeout(() => reject(Error(tx('请先点击页面以启用声音'))), 1000)),
      ])
    }
    const tone = audio.createOscillator(),
      level = audio.createGain()
    const t = audio.currentTime
    tone.frequency.value = 740
    level.gain.setValueAtTime(0, t)
    level.gain.linearRampToValueAtTime(0.12, t + 0.016)
    level.gain.exponentialRampToValueAtTime(0.0001, t + 0.32)
    tone.connect(level).connect(audio.destination)
    await new Promise<void>((resolve) => {
      tone.onended = () => resolve()
      tone.start()
      tone.stop(t + 0.34)
    })
  } finally {
    await audio.close()
  }
}
export async function setNoticeMode(mode: NoticeMode) {
  if (mode === 'system') {
    if (typeof Notification === 'undefined' || (await Notification.requestPermission()) !== 'granted')
      throw Error(tx('系统通知未获授权，可选择提示音。'))
  }
  if (mode === 'sound') await playCue()
  if (mode !== 'off' && noticeMode() === 'off') {
    const data = await api<{ notices: Notices }>(
      '/monitor?counts=true&notices=-1',
      undefined,
      true,
      AbortSignal.timeout(7000),
    )
    saveCursor(data.notices.cursor)
  }
  if (mode === 'off') saveCursor(-1)
  fallback = mode
  try {
    localStorage.setItem(key, mode)
  } catch {
    /* memory only */
  }
}
export function announce(notices: Notices | undefined, message: (s: string) => void) {
  const mode = noticeMode()
  if (!notices || mode === 'off') return
  const previous = cursor()
  const items = notices.items.filter((r) => r.cursor > previous && r.status !== 'canceled')
  saveCursor(notices.cursor)
  if (!items.length || previous < 0) return
  const last = items.at(-1)!
  const text =
    (items.length > 1 ? tx('{0} 项训练结束 · ', items.length) : '') +
    last.name +
    ' · ' +
    statuses[last.status]
  message(text)
  if (mode === 'system') {
    try {
      if (Notification.permission === 'granted') {
        new Notification(tx('LP-LatentPilot · 训练提醒'), { body: text, tag: 'lp-run-' + last.id })
        return
      }
    } catch {
      /* A webview can revoke notification permission at any time. */
    }
    message(tx('{0} · 系统通知不可用', text))
  } else void playCue().catch(() => message(tx('{0} · 当前窗口未允许播放声音', text)))
}

// Only opted-in hidden windows need the tiny completion cursor. No detail streams,
// model checks, or periodic work for hidden windows with notifications off.
export function backgroundNotices(message: (s: string) => void) {
  let timer = 0
  let active: AbortController | undefined
  function stop() {
    clearTimeout(timer)
    active?.abort()
    active = undefined
  }
  async function tick() {
    if (!document.hidden || !noticeQuery()) return
    const turn = (active = new AbortController())
    try {
      const data = await api<{ notices?: Notices }>(
        '/monitor?counts=true' + noticeQuery(),
        undefined,
        true,
        AbortSignal.any([turn.signal, AbortSignal.timeout(7000)]),
      )
      if (active === turn) announce(data.notices, message)
    } catch {
      /* The visible monitor handles reconnection. */
    }
    if (active === turn) schedule()
  }
  function schedule() {
    stop()
    if (document.hidden && noticeQuery()) timer = window.setTimeout(tick, 10000)
  }
  window.addEventListener('pagehide', stop)
  document.addEventListener('visibilitychange', schedule)
  schedule()
  return () => {
    stop()
    document.removeEventListener('visibilitychange', schedule)
    window.removeEventListener('pagehide', stop)
  }
}
