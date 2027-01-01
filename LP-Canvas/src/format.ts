import { dateFormatter } from './i18n/core.ts'

const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
const byteFormat = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 2 })
const time = { hour: '2-digit', minute: '2-digit', hour12: false } as const
const clock = dateFormatter(time)
const date = dateFormatter({ month: 'numeric', day: 'numeric', ...time })

// Server run timestamps use seconds. Library revisions use milliseconds
// and keep their own formatter.
export function runTime(seconds: number, timeOnly = false) {
  const ms = seconds * 1000
  return Number.isFinite(ms) && Math.abs(ms) <= 8.64e15 ? (timeOnly ? clock : date).format(ms) : '—'
}

export function bytes(n: number) {
  let k = 0
  while (n >= 1024 && k < units.length - 1) {
    n /= 1024
    k++
  }
  return byteFormat.format(n) + ' ' + units[k]
}

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}
