export type InstalledVersion = { trainer: string; canvas: string; revision: number }
export type UpdateMessage = { message: string; message_en?: string }
type Status = { current: InstalledVersion } & Partial<UpdateMessage>
type Candidate = Status & {
  state: 'available' | 'ready'
  release: InstalledVersion
  token: string
  bytes: number
  notes: string
  notes_en?: string
  dependencies: boolean
}
type Online = Status & { state: 'online'; revision: number; trainer: string; token: string; bytes: number }
export type UpdateState = (Status & { state: 'idle' | 'current' }) | Candidate | Online
export type UpdateEvent =
  UpdateState | { state: 'source' | 'cancelled' } | ({ state: 'progress' | 'error' } & UpdateMessage)

export function updateNotes(item: Pick<Candidate, 'notes' | 'notes_en'>, english: boolean) {
  return (english && item.notes_en) || item.notes || item.notes_en || ''
}

function validNotes(value: unknown) {
  // Match the Python validator's Unicode code point limit, including emoji.
  return typeof value === 'string' && [...value].length <= 1200
}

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
    if (info.message_en !== undefined && typeof info.message_en !== 'string') return
    if (['error', 'progress'].includes(info.state) && typeof info.message === 'string')
      return {
        state: info.state,
        message: info.message.slice(0, 500),
        ...(info.message_en ? { message_en: info.message_en.slice(0, 500) } : {}),
      }
    if (!version(info.current)) return
    if (info.message !== undefined && typeof info.message !== 'string') return
    if (['idle', 'current'].includes(info.state)) return info
    if (
      typeof info.token !== 'string' ||
      !/^[0-9a-f]{64}$/.test(info.token) ||
      !Number.isSafeInteger(info.bytes) ||
      info.bytes <= 0 ||
      info.bytes > 64 * 1024 * 1024
    )
      return
    if (
      info.state === 'online' &&
      version({ trainer: info.trainer, revision: info.revision, canvas: info.current.canvas }) &&
      info.revision > info.current.revision
    )
      return info
    if (
      ['available', 'ready'].includes(info.state) &&
      version(info.release) &&
      info.release.revision > info.current.revision &&
      typeof info.dependencies === 'boolean' &&
      validNotes(info.notes) &&
      (info.notes_en === undefined || validNotes(info.notes_en))
    )
      return info
  } catch {
    return
  }
}
