import { engineMessage } from '../i18n/engine.ts'
import { tx } from '../i18n/core.ts'
import { shallowRef } from 'vue'
import { api, notify, snapshot } from '../client'
import { definitiveRejection } from '../http'
import { id } from '../flow/graph'
import { exchange } from '../flow/documents'
import { engineFlow } from '../flow/outputLinks'
import { dataIssue } from '../flow/dataNames'
import { batchBranch, batchCopy, maxBatchJobs, type DatasetChoice } from '../flow/batch'
import { requestCheck } from '../flow/checkRequest'
import type { Workflow } from '../flow/types'
import { directoryId } from '../flow/resources'
import { fetchItem } from '../library/state'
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
  const result = await requestCheck(
    { flow, target, scope: 'train', batch: true },
    caps,
    signal,
    ({ progress: p }) => {
      if (p && p.total > 0) progress(tx('校验文件 {0}%', Math.floor((p.bytes / p.total) * 100)))
    },
  )
  if (result.error) throw Error(engineMessage(dataIssue(result.error.message, result.error.port)))
  if (result.state === 'download') throw Error(tx('本地缺少模型，请先在单任务预检中确认下载'))
  if (
    result.state !== 'ready' ||
    !result.expires ||
    !result.plan ||
    !result.preview ||
    !expected ||
    result.effective?.output?.name !== expected
  )
    throw Error(result.reason || tx('预检结果不完整，请重新检查'))
  return {
    id: result.id,
    expires: result.expires,
    steps: result.plan.total_steps,
    examples: result.plan.examples,
    path: result.preview,
  }
}

export async function submitBatch(plans?: BatchPlan[]) {
  const body = pendingBatch.value ?? (plans && { request_id: id(), checks: plans.map((p) => p.id) })
  if (!body) throw Error(tx('请先完成批量预检'))
  remember(body)
  let keys: string[]
  try {
    const receipt = snapshot.value.capabilities.features.includes('submission_receipt')
    const { ids, request_id } = await api<{ ids: string[]; request_id?: string }>(
      '/runs/batch',
      body,
      true,
      AbortSignal.timeout(30000),
    )
    if (
      ((receipt || request_id !== undefined) && request_id !== body.request_id) ||
      !Array.isArray(ids) ||
      ids.length !== body.checks.length ||
      new Set(ids).size !== ids.length ||
      !ids.every(validId)
    )
      throw Error(tx('响应不完整'))
    keys = ids
  } catch (e) {
    if (definitiveRejection(e)) remember()
    throw e
  }
  remember()
  notify(tx('已提交 {0} 项独立训练，按队列顺序运行', keys.length))
  try {
    await followSubmission(await api<Run>('/runs/' + keys[0]))
  } catch {
    notify(tx('已入队，请到任务队列刷新进度。'))
  }
}
