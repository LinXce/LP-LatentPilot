import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef } from 'vue'
import { api, notify, snapshot } from '../client'
import { definitiveRejection } from '../http'
import { checkedFlow, check, checkExpired, dismiss, showCheck } from '../flow/preflight'
import { engineFlow } from '../flow/outputLinks'
import { id, readWorkflow } from '../flow/graph'
import type { Workflow } from '../flow/types'
import type { Run } from './protocol'
import { connected, followSubmission } from './monitor'

const retryKey = 'lp.canvas.pending'
export const canSubmit = computed(
  () =>
    connected.value &&
    ['stream', 'control', 'checks'].every((feature) =>
      snapshot.value.capabilities.features.includes(feature),
    ),
)
export const busy = ref(false)
export const issue = ref('')
export const pending = shallowRef(readPending())
type RunRequest = {
  request_id: string
  check_id: string
  target: string
  flow: Workflow
  allow_download: boolean
}
function readPending() {
  let raw: string | null
  try {
    raw = sessionStorage.getItem(retryKey)
  } catch {
    return null
  }
  if (raw === null) return null
  try {
    const req: RunRequest | null = JSON.parse(raw)
    if (
      req?.flow &&
      typeof req.request_id === 'string' &&
      /^[\w-]{12,96}$/.test(req.request_id) &&
      typeof req.check_id === 'string' &&
      /^[\w-]{1,96}$/.test(req.check_id) &&
      typeof req.allow_download === 'boolean' &&
      req.target === req.flow.target
    ) {
      // Validate a copy. A migration of the saved links would change the
      // request fingerprint and prevent an idempotent retry.
      const flow = readWorkflow(JSON.stringify(req.flow))
      if (flow.nodes.some((n) => n.id === req.target && n.kind === 'train')) return req
    }
  } catch {
    // Malformed JSON or an incompatible workflow. Keep other session data.
  }
  try {
    sessionStorage.removeItem(retryKey)
  } catch {
    // The session may be read-only.
  }
  notify(tx('无法恢复上次提交记录，请先核对任务队列，避免重复训练。'))
  return null
}
function remember(req: RunRequest | null) {
  pending.value = req
  try {
    if (req) sessionStorage.setItem(retryKey, JSON.stringify(req))
    else sessionStorage.removeItem(retryKey)
  } catch {
    /* keep in memory */
  }
}
// Only a usable acknowledgement or a definite rejection settles the request.
// A lost or incomplete response must keep the exact body for an idempotent retry.
async function requestRun(body: RunRequest, retry: boolean) {
  try {
    const receipt = snapshot.value.capabilities.features.includes('submission_receipt')
    const row = await api<Run & { request_id?: string }>('/runs', body, true, AbortSignal.timeout(20000))
    if (
      typeof row?.id !== 'string' ||
      !/^[a-f0-9]{32}$/.test(row.id) ||
      row.workflow !== body.flow.id ||
      row.target !== body.target ||
      ((receipt || row.request_id !== undefined) && row.request_id !== body.request_id)
    )
      throw Error(tx('任务回执与当前提交不匹配'))
    return row
  } catch (e) {
    if (definitiveRejection(e)) {
      remember(null)
      issue.value = e.message
    } else issue.value = tx('提交结果未知。可用原编号重试，避免重复训练。')
    if (retry) notify(issue.value)
  }
}
export async function enqueue(approved = false, retry = false) {
  if (busy.value) return
  if (!canSubmit.value) {
    notify(tx('服务缺少任务控制或事件接口，无法提交训练'))
    return
  }
  const flow = checkedFlow.value
  if (
    !retry &&
    (pending.value ||
      !showCheck.value ||
      !flow ||
      !check.value?.id ||
      check.value.scope !== 'train' ||
      check.value.target !== flow.target ||
      check.value.state !== (approved ? 'download' : 'ready') ||
      check.value.error ||
      checkExpired())
  )
    return
  const body = retry
    ? pending.value
    : check.value && flow
      ? {
          request_id: id(),
          check_id: check.value.id,
          target: flow.target,
          flow: engineFlow(flow, snapshot.value.capabilities),
          allow_download: approved,
        }
      : null
  if (!body) return
  busy.value = true
  issue.value = ''
  remember(body)
  try {
    const row = await requestRun(body, retry)
    if (!row) return
    remember(null)
    dismiss()
    await followSubmission(row)
  } catch {
    notify(tx('任务已入队，暂时无法显示进度。请在任务队列刷新。'))
  } finally {
    busy.value = false
  }
}
