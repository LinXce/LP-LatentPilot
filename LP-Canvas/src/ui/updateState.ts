export type InstalledVersion = { trainer: string; canvas: string; revision: number }
type Status = { current: InstalledVersion; message?: string }
type Candidate = Status & {
  state: 'available' | 'ready'
  release: InstalledVersion
  token: string
  bytes: number
  notes: string
  dependencies: boolean
}
export type UpdateState = (Status & { state: 'idle' | 'current' }) | Candidate
export type UpdateEvent =
  UpdateState | { state: 'source' | 'cancelled' } | { state: 'progress' | 'error'; message: string }

function version(value: unknown): value is InstalledVersion {
  if (!value || typeof value !== 'object') return false
  const { trainer, canvas, revision } = value as InstalledVersion
  return (
    Number.isSafeInteger(revision) &&
    revision >= 0 &&
    [trainer, canvas].every((s) => typeof s === 'string' && /^\d+\.\d+\.\d+([.-]dev\.?\d+)?$/.test(s))
  )
}
export function readUpdate(data: string): UpdateEvent | undefined {
  if (data.length > 16384) return
  try {
    const info = JSON.parse(data)
    if (!info || typeof info !== 'object') return
    if (['source', 'cancelled'].includes(info.state)) return { state: info.state }
    if (['error', 'progress'].includes(info.state) && typeof info.message === 'string')
      return { state: info.state, message: info.message.slice(0, 500) }
    if (!version(info.current)) return
    if (info.message !== undefined && typeof info.message !== 'string') return
    if (['idle', 'current'].includes(info.state)) return info
    if (
      ['available', 'ready'].includes(info.state) &&
      version(info.release) &&
      info.release.revision > info.current.revision &&
      Number.isSafeInteger(info.bytes) &&
      info.bytes > 0 &&
      info.bytes <= 64 * 1024 * 1024 &&
      typeof info.dependencies === 'boolean' &&
      typeof info.notes === 'string' &&
      typeof info.token === 'string' &&
      /^[0-9a-f]{64}$/.test(info.token)
    )
      return info
  } catch {
    return
  }
}
