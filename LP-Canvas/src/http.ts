import { engineMessage } from './i18n/engine.ts'
import { shallowRef } from 'vue'
import { tx } from './i18n/core.ts'
import { dataIssue } from './flow/dataNames'
import type { Issue } from './flow/types'

const prefix = '/api/v1'
let token = ''
let session: Promise<string> | undefined
export const installation = shallowRef<'git' | 'source' | 'windows' | 'linux' | 'unknown'>('unknown')
export function resetSession() {
  token = ''
  installation.value = 'unknown'
}
export class ApiError extends Error {
  constructor(
    public issue: Issue,
    public status: number,
  ) {
    super(engineMessage(dataIssue(issue.message, issue.port)))
  }
}
// A rejected session or a temporary response can follow a successful admission
// whose first reply was lost. Retry the original request id in those cases.
export function definitiveRejection(error: unknown): error is ApiError {
  return (
    error instanceof ApiError &&
    error.status >= 400 &&
    error.status < 500 &&
    ![401, 403, 408, 425, 429].includes(error.status)
  )
}
async function handshake() {
  if (!session)
    session = fetch(prefix + '/session', {
      headers: { 'X-LP-Canvas': '1' },
      signal: AbortSignal.timeout(4500),
    })
      .then(async (r) => {
        if (!r.ok || !r.headers.get('Content-Type')?.includes('json'))
          throw Error(tx('未连接本地引擎，仍可编辑工作流'))
        const data = await r.json()
        if (data.api !== 1 || !data.token) throw Error(tx('本地接口版本不兼容'))
        installation.value = ['git', 'source', 'windows', 'linux'].includes(data.installation)
          ? data.installation
          : 'unknown'
        return (token = data.token)
      })
      .finally(() => (session = undefined))
  return session
}
export async function api<T>(path: string, body?: unknown, retry = true, signal?: AbortSignal): Promise<T> {
  signal?.throwIfAborted()
  const auth = token || (await handshake())
  return request<T>(auth, path, body, retry, signal)
}

// A background poll may reconnect while a confirmation dialog is open.
// The reviewed action must stay bound to the original service instance.
export async function pinSession() {
  const auth = await handshake()
  return <T>(path: string, body?: unknown, signal?: AbortSignal) =>
    request<T>(auth, path, body, false, signal)
}
export type PinnedRequest = Awaited<ReturnType<typeof pinSession>>

async function request<T>(auth: string, path: string, body: unknown, retry: boolean, signal?: AbortSignal) {
  const r = await fetch(prefix + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { 'X-LP-Session': auth, 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal: signal ?? AbortSignal.timeout(body === undefined ? 15000 : 200000),
  })
  if (r.status === 403 && retry) {
    if (auth === token) resetSession()
    return api<T>(path, body, false, signal)
  }
  if (!r.headers.get('Content-Type')?.includes('json')) throw Error(tx('未收到引擎响应，请检查服务'))
  const result = await r.json()
  if (!r.ok) throw new ApiError(result.error || { message: tx('请求失败 {0}', r.status) }, r.status)
  return result as T
}
