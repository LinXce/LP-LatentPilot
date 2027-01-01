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
  const notes = ['分享副本不含本机路径']
  if (result.unbound) notes.push((offered ? '' : '离线 · ') + result.unbound + ' 项需手动绑定')
  if (result.removed) notes.push('已移除 ' + result.removed + ' 条单图调整')
  if (result.redacted) notes.push('已隐藏 ' + result.redacted + ' 处含路径的文字')
  notes.push('分享前请检查提示词及资源名称')
  notify(notes.join('，'))
  return { name: result.flow.name, text: encodeWorkflow(result.flow, true) }
}

export async function matchLocal(w: Workflow) {
  const result = await bindWorkflow(w, canLink() ? local : undefined)
  if (result.count || result.matched) {
    notify(
      '已匹配 ' +
        result.matched +
        ' 项本机路径' +
        (result.count
          ? '，还有 ' + result.count + ' 项待绑定，请打开「训练准备」核对'
          : '，请在预检中核对输入'),
    )
  }
  return result
}
export async function importLocal(file: File) {
  const w = await readWorkflowFile(file)
  try {
    return (await matchLocal(w)).flow
  } catch {
    notify('暂时无法匹配本机资源，已保留原引用，可在「训练准备」中重试')
    return w
  }
}
