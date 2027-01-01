import { tx } from '../i18n/core.ts'
import { api, notify, online, snapshot, updateRoots } from '../client'
import { exchange, readWorkflowFile } from './documents'
import { bindWorkflow, sharedWorkflow, type LinkService } from './workflowLinks'
import { encodeWorkflow } from './workflowSize'
import type { Params, Workflow } from './types'

const endpoint = '/library/workflow-links'
export function canLink() {
  return online.value && snapshot.value.capabilities.features.includes('workflow_links')
}
const local: LinkService = {
  async identify(entries) {
    return (await api<{ entries: (string | null)[] }>(endpoint, { action: 'identify', entries })).entries
  },
  async resolve(entries) {
    const result = await api<{ entries: (Params | null)[] }>(endpoint, { action: 'resolve', entries })
    await updateRoots()
    return result.entries
  },
}
export async function forExport(w: Workflow, machine = false) {
  const engine = snapshot.value.capabilities.engine_version
  if (machine) return { name: w.name, text: encodeWorkflow(exchange(w, engine), true) }
  let offered = canLink()
  const service: LinkService = {
    ...local,
    async identify(entries) {
      try {
        return await local.identify(entries)
      } catch {
        offered = false
        return []
      }
    },
  }
  const result = await sharedWorkflow(w, engine, offered ? service : undefined)
  const notes = [tx('分享副本不含本机路径')]
  if (result.unbound) notes.push(tx('{0} 项需手动绑定', (offered ? '' : tx('离线 · ')) + result.unbound))
  if (result.removed) notes.push(tx('已移除 {0} 条单图调整', result.removed))
  if (result.redacted) notes.push(tx('已隐藏 {0} 处含路径的文字', result.redacted))
  notes.push(tx('分享前请检查提示词及资源名称'))
  notify(notes.join('，'))
  return { name: result.flow.name, text: encodeWorkflow(result.flow, true) }
}

export async function matchLocal(w: Workflow) {
  const result = await bindWorkflow(w, canLink() ? local : undefined)
  if (result.count || result.matched) {
    notify(
      tx(
        '已匹配 {0} 项本机路径{1}',
        result.matched,
        result.count
          ? tx('，还有 {0} 项待绑定，请打开「训练准备」核对', result.count)
          : tx('，请在预检中核对输入'),
      ),
    )
  }
  return result
}
export async function importLocal(file: File) {
  const w = await readWorkflowFile(file)
  try {
    return (await matchLocal(w)).flow
  } catch {
    notify(tx('暂时无法匹配本机资源，已保留原引用，可在「训练准备」中重试'))
    return w
  }
}
