import { tx } from '../i18n/core.ts'
import { pinSession } from '../http'
import type { History, Run } from './protocol'

export async function reviewShutdown() {
  const request = await pinSession()
  const path = '/runs?active=true&limit=100'
  const jobs: Pick<Run, 'id' | 'name' | 'status'>[] = []
  const seen = new Set<string>()
  const changed = tx('活动任务已变化，请重新检查退出清单')
  let page = await request<History>(path)
  const { total, paused, operation } = page
  if (operation && (total || !/^[a-f0-9]{32}$/.test(operation.id) || !operation.name)) throw Error(changed)
  for (;;) {
    if (
      page.total !== total ||
      page.operation?.id !== operation?.id ||
      (page.active !== undefined && page.active !== total) ||
      page.paused !== paused
    )
      throw Error(changed)
    for (const { id, name, status } of page.runs) {
      if (seen.has(id)) throw Error(changed)
      seen.add(id)
      jobs.push({ id, name, status })
    }
    if (jobs.length === total) break
    if (!page.runs.length || jobs.length > total) throw Error(changed)
    page = await request<History>(path + '&offset=' + jobs.length)
  }
  const queued = jobs.filter((r) => r.status === 'queued').length
  const body = { ids: [...seen], queued, confirm: true, operation_id: operation?.id }
  return { jobs, operation, stop: () => request('/service/shutdown', body) }
}
