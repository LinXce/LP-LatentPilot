import { computed, ref, shallowRef } from 'vue'
import { offline } from './flow/graph'
import { nodeSearch } from './flow/nodeSearch'
import type { Capabilities, Catalog, Issue, Place, Snapshot } from './flow/types'

const prefix = '/api/v1'
let token = ''
let session: Promise<string> | undefined
export const snapshot = shallowRef<Snapshot>(offline)
export const specs = computed(() => snapshot.value.capabilities.nodes)
export const matchesNode = computed(() => nodeSearch(snapshot.value))
export const online = ref(false)
export const connecting = ref(false)
export const reason = ref('')
export const roots = shallowRef<Place[]>([])
export const toast = ref('')
let toastTime: number
export function notify(message: unknown) {
  window.clearTimeout(toastTime)
  toast.value = message instanceof Error ? message.message : String(message)
  toastTime = window.setTimeout(() => (toast.value = ''), 4700)
}
export class ApiError extends Error {
  constructor(
    public issue: Issue,
    public status: number,
  ) {
    super(issue.message)
  }
}
async function handshake() {
  if (!session)
    session = fetch(prefix + '/session', {
      headers: { 'X-LP-Canvas': '1' },
      signal: AbortSignal.timeout(4500),
    })
      .then(async (r) => {
        if (!r.ok || !r.headers.get('Content-Type')?.includes('json'))
          throw Error('未连接本地引擎，仍可编辑工作流')
        const data = await r.json()
        if (data.api !== 1 || !data.token) throw Error('本地接口版本不兼容')
        return (token = data.token)
      })
      .finally(() => (session = undefined))
  return session
}
export async function api<T>(path: string, body?: unknown, retry = true, signal?: AbortSignal): Promise<T> {
  const auth = token || (await handshake())
  const r = await fetch(prefix + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { 'X-LP-Session': auth, 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal: signal ?? AbortSignal.timeout(body === undefined ? 15000 : 200000),
  })
  if (r.status === 403 && retry) {
    token = ''
    return api<T>(path, body, false, signal)
  }
  if (!r.headers.get('Content-Type')?.includes('json')) throw Error('未收到引擎响应，请检查服务')
  const result = await r.json()
  if (!r.ok) throw new ApiError(result.error || { message: '请求失败 ' + r.status }, r.status)
  return result as T
}
export async function updateRoots() {
  roots.value = (await api<{ roots: Place[] }>('/resources')).roots
}
export async function reconnect() {
  if (location.protocol === 'file:') {
    online.value = false
    reason.value = '本机文件模式可离线编辑。训练时请用 LP-Trainer 服务打开画布。'
    return
  }
  if (connecting.value) return
  connecting.value = true
  try {
    token = ''
    const cap = await api<Capabilities>('/capabilities')
    if (cap.closing) throw Error('服务正在正常退出')
    if (cap.api !== 1 || cap.workflow !== 1) throw Error('服务版本不兼容')
    const catalogs: Record<string, Catalog> = {}
    await Promise.all(
      cap.components.compatibility.map(async (pair) => {
        const got = await api<Catalog>(
          '/catalog?' + new URLSearchParams({ base_model: pair.base_model, adapter: pair.adapter }),
        )
        catalogs[pair.base_model + '/' + pair.adapter] = got
      }),
    )
    await updateRoots()
    snapshot.value = { capabilities: cap, catalogs }
    online.value = true
    reason.value = ''
  } catch (e) {
    online.value = false
    reason.value = e instanceof Error ? e.message : '服务不可用'
  } finally {
    connecting.value = false
  }
}
