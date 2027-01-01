import { tx } from '../i18n/core.ts'
import { ref } from 'vue'
import { api, notify, snapshot } from '../client'
import { leaveSnapshot, readSnapshot, openPage, selected, doc, inspecting } from '../flow/editor'
import { before, branchCatalog, node, readWorkflow } from '../flow/graph'
import { providers } from '../flow/valueLinks'
import type { Workflow } from '../flow/types'
import type { Snapshot } from './protocol'
import { panel, target } from './state'
import { repairDraft, type RecoveryChange } from './recovery'
import { preflight } from '../flow/preflight'
export const creating = ref(false)
export const requestSnapshot = (run: string, signal?: AbortSignal) =>
  api<Snapshot>('/runs/' + run + '/snapshot', undefined, true, signal)
export function viewGraph(run: string, info: Snapshot, keepPanel = false) {
  try {
    const w = readWorkflow(JSON.stringify(info.flow))
    // Render the recorded value on the read-only copy when an older engine's
    // implicit optimizer differs from today's default.
    const optimizer = before(w, info.target, 'optimizer')
    const prior = info.config.training?.optimizer
    const key = 'training.optimizer'
    if (
      optimizer &&
      typeof prior === 'string' &&
      prior !== branchCatalog(w, node(w, info.target) ?? optimizer, snapshot.value).fields[key]?.default &&
      !(key in optimizer.params) &&
      !providers(w, optimizer).has(key)
    )
      optimizer.params[key] = prior
    readSnapshot(w, run)
    if (!keepPanel) panel.value = false
  } catch (e) {
    notify(e)
  }
}
export const loadingGraph = ref(false)
export async function inspectRun(run: string) {
  if (loadingGraph.value) return
  const previous = doc.value
  loadingGraph.value = true
  try {
    const info = await requestSnapshot(run)
    if (target.value?.id !== run || !panel.value) return
    if (doc.value !== previous) throw Error(tx('画布已更改，请重新选择快照'))
    viewGraph(run, info, true)
  } catch (e) {
    notify(e)
  } finally {
    loadingGraph.value = false
  }
}
export async function derive(
  run: string,
  mode: 'copy' | 'state' | 'weights' | 'extend' = 'copy',
  asset?: string,
  additional?: number,
  recovery?: { change?: RecoveryChange; inspect: boolean },
) {
  if (creating.value) return
  const was = doc.value
  creating.value = true
  try {
    const result = await api<{
      flow: Workflow
      version_changed: boolean
      replaced_initialization?: boolean
    }>('/runs/' + run + '/derive', {
      mode,
      asset,
      additional,
    })
    let flow = readWorkflow(JSON.stringify(result.flow))
    let focus = ''
    if (recovery?.change) {
      const patched = repairDraft(flow, snapshot.value.capabilities.nodes, recovery.change)
      flow = readWorkflow(JSON.stringify(patched.flow))
      focus = patched.focus
    }
    // Respect a task switch or dismissed monitor while the engine prepares the copy.
    if (
      (recovery || mode !== 'copy' || inspecting.value !== run) &&
      (target.value?.id !== run || !panel.value)
    )
      return
    if (doc.value !== was) throw Error(tx('画布已更改，请重新选择来源'))
    leaveSnapshot()
    if (!openPage(flow)) throw Error(tx('无法打开新草稿，请先退出只读画布。'))
    panel.value = false
    const start = flow.edges.find((e) => e.target === flow.target && e.port === 'initial')
    if (mode !== 'copy' && start) selected.value = [start.source]
    if (focus) selected.value = [focus]
    const message =
      mode === 'extend'
        ? tx('已创建追加训练草稿，请核对预检中的学习率和总步数')
        : mode === 'state'
          ? tx('已创建续训草稿，保留原总步数')
          : mode === 'weights'
            ? result.replaced_initialization
              ? tx('已用权重替代本分支的 SVD 初始化和校准，将从第 0 步训练')
              : tx('已导入权重，将从第 0 步重新训练')
            : tx('已复制为新工作流')
    notify(
      result.version_changed
        ? tx(
            '{0}。请核对原引擎 {1} 与 {2} 的默认值差异',
            message,
            flow.engine,
            snapshot.value.capabilities.engine_version,
          )
        : message,
    )
    if (recovery?.inspect) await preflight('train', flow.target, 'inspect')
  } catch (e) {
    if (recovery) throw e
    notify(e)
  } finally {
    creating.value = false
  }
}
