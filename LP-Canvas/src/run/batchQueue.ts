import { shallowRef } from 'vue'
import { api, ApiError, notify, snapshot } from '../client'
import { id } from '../flow/graph'
import { exchange } from '../flow/documents'
import { engineFlow } from '../flow/outputLinks'
import { dataIssue } from '../flow/dataNames'
import { batchBranch, batchCopy, maxBatchJobs, type DatasetChoice } from '../flow/batch'
import type { Check } from '../flow/checkReport'
import type { Workflow } from '../flow/types'
import { directoryId } from '../flow/resources'
import { fetchItem } from '../library/state'
import { waitForVisibility } from '../visibility'
import { followSubmission } from './monitor'
import type { Run } from './protocol'

type Request = { request_id: string; checks: string[] }
const storage = 'lp.canvas.batch.pending'
const validId = (s: unknown) => typeof s === 'string' && /^[a-f0-9]{32}$/.test(s)
function readPending() {
  try {
    const row = JSON.parse(sessionStorage.getItem(storage) || 'null')
    if (
      row &&
      validId(row.request_id) &&
      Array.isArray(row.checks) &&
      row.checks.length >= 2 &&
      row.checks.length <= maxBatchJobs &&
      row.checks.every(validId)
    )
      return { request_id: row.request_id, checks: row.checks } as Request
  } catch {
    /* Only explicit retries can send a pending request. */
  }
}
export const pendingBatch = shallowRef(readPending())
function remember(row?: Request) {
  pendingBatch.value = row
  try {
    if (row) sessionStorage.setItem(storage, JSON.stringify(row))
    else sessionStorage.removeItem(storage)
  } catch {
    /* Keep this session's in-memory copy. */
  }
}
export type BatchPlan = { id: string; expires: number; steps: number; examples: number; path: string }

export async function checkBatchItem(
  source: Workflow,
  host: string,
  pick: DatasetChoice,
  index: number,
  signal: AbortSignal,
  progress: (percent: string) => void,
): Promise<BatchPlan> {
  const item = await fetchItem(pick.id, AbortSignal.any([signal, AbortSignal.timeout(15000)]))
  const copy = batchCopy(source, host, pick, item, index, directoryId)
  const expected = batchBranch(copy).output?.params['output.name']
  const caps = snapshot.value.capabilities
  const flow = engineFlow(exchange(copy, caps.engine_version), caps)
  const target = flow.target
  const check = await api<{ id: string }>(
    '/checks',
    { flow, target, batch: true },
    false,
    AbortSignal.any([signal, AbortSignal.timeout(30000)]),
  )
  if (!validId(check.id)) throw Error('未收到预检编号')
  while (true) {
    if (document.hidden) await waitForVisibility(signal)
    const result = await api<Check>(
      '/checks/' + check.id,
      undefined,
      false,
      AbortSignal.any([signal, AbortSignal.timeout(30000)]),
    )
    if (result.error) throw Error(dataIssue(result.error.message, result.error.port))
    if (result.id !== check.id || result.scope !== 'train') throw Error('预检编号或类型不匹配')
    if (result.state === 'checking') {
      const p = result.progress
      if (p && p.total > 0) progress('校验文件 ' + Math.floor((p.bytes / p.total) * 100) + '%')
      await new Promise((r) => setTimeout(r, 350))
      continue
    }
    if (result.state === 'download') throw Error('本地缺少模型，请先在单任务预检中确认下载')
    if (
      result.target !== target ||
      result.state !== 'ready' ||
      !result.expires ||
      !result.plan ||
      !result.preview ||
      !expected ||
      result.effective?.output?.name !== expected
    )
      throw Error(result.reason || '预检结果不完整，请重新检查')
    return {
      id: result.id,
      expires: result.expires,
      steps: result.plan.total_steps,
      examples: result.plan.examples,
      path: result.preview,
    }
  }
}

export async function submitBatch(plans?: BatchPlan[]) {
  const body = pendingBatch.value ?? (plans && { request_id: id(), checks: plans.map((p) => p.id) })
  if (!body) throw Error('请先完成批量预检')
  remember(body)
  let keys: string[]
  try {
    const { ids } = await api<{ ids: string[] }>('/runs/batch', body, true, AbortSignal.timeout(30000))
    if (
      !Array.isArray(ids) ||
      ids.length !== body.checks.length ||
      new Set(ids).size !== ids.length ||
      !ids.every(validId)
    )
      throw Error('响应不完整')
    keys = ids
  } catch (e) {
    if (e instanceof ApiError && e.status < 500 && e.status !== 403) remember()
    throw e
  }
  remember()
  notify('已提交 ' + keys.length + ' 项独立训练，按队列顺序运行')
  try {
    await followSubmission(await api<Run>('/runs/' + keys[0]))
  } catch {
    notify('已入队，请到任务队列刷新进度。')
  }
}
