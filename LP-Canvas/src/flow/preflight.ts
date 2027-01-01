import { tx } from '../i18n/core.ts'
import { errorMessage } from '../format'
import type { Check } from './checkReport'
import { requestCheck } from './checkRequest'
import { dataIssue } from './dataNames'
import { upstream } from './graph'
import { finishDraftInput } from './draftInput'
import { engineFlow } from './outputLinks'
import { fieldsFor } from './fields'
import { issueText } from './fieldIssues'
import { parameterRows } from './parameterRows'
import { label } from './labels'
import { branchIndex } from './branches'
import { optionalSizeFields, sizeUpgrade } from './size'
import { computed, ref, shallowRef, watch } from 'vue'
import type { Workflow, Capabilities } from './types'
import { connecting, notify, online, snapshot } from '../client'
import { activePage, doc, draft, edit, jump, readonly } from './editor'
import { differences, exchange } from './documents'

export const check = shallowRef<Check>()
const inspectedFlow = shallowRef<Workflow>()
export const showCheck = ref(false),
  importDialog = ref(false)
const fixContext = shallowRef<{ original: Workflow; page: string; service: Capabilities; report: Check }>()
export const canAdjustChecked = computed(() => {
  const source = fixContext.value
  return (
    !!source &&
    showCheck.value &&
    source.report === check.value &&
    !readonly.value &&
    online.value &&
    !connecting.value &&
    source.original === doc.value &&
    source.service === snapshot.value.capabilities &&
    source.page === activePage.value.key
  )
})
// A workflow id can occur on several tabs. A reconnect can also replace an
// engine with another instance reporting the same version.
const versionContext = shallowRef<{
  id: string
  page: string
  source: string
  service: Capabilities
  reviewDefaults: boolean
}>()
export const engineReview = computed(() => {
  const context = versionContext.value
  const report = check.value
  const flow = inspectedFlow.value
  if (
    !context ||
    !showCheck.value ||
    !online.value ||
    connecting.value ||
    readonly.value ||
    context.page !== activePage.value.key ||
    context.service !== snapshot.value.capabilities ||
    !flow ||
    flow.id !== doc.value.id ||
    flow.revision !== doc.value.revision ||
    flow.engine !== doc.value.engine ||
    flow.target !== doc.value.target ||
    !report?.id ||
    report.id !== context.id ||
    report.scope !== 'train' ||
    report.state !== 'ready' ||
    report.error ||
    report.target !== flow.target
  )
    return
  const current = context.service.engine_version
  return {
    source: context.source,
    current,
    updated: flow.engine === current,
    reviewDefaults: context.reviewDefaults,
  }
})
// First save may name an imported workflow while the preflight dialog is open.
// Preserve the checked inputs, including fields omitted from the request.
export const checkedFlow = computed(() => {
  const flow = inspectedFlow.value
  return flow && engineReview.value?.updated && doc.value.name !== flow.name
    ? { ...flow, name: doc.value.name }
    : flow
})
export function checkExpired() {
  const expires = check.value?.expires
  return typeof expires === 'number' && Date.now() >= expires * 1000
}
export function acceptCheckedEngine() {
  const review = engineReview.value
  const flow = inspectedFlow.value
  if (!review || review.updated || !flow || activePage.value.saving || checkExpired()) return false
  if (!edit({ engine: review.current })) return false
  // Keep the exact checked parameters, including implicit defaults. Only
  // provenance and revision change in the snapshot sent to the queue.
  inspectedFlow.value = { ...flow, engine: review.current, revision: doc.value.revision }
  return true
}
export const canPreview = computed(() => {
  const features = snapshot.value.capabilities.features
  return online.value && features.includes('checks') && features.includes('preview')
})
let active: AbortController | undefined
// One bounded in-memory preview. It is not part of the saved graph, run or
// diagnostic data. Moving the graph does not invalidate a previously read crop.
const preview = shallowRef<{ flow: Workflow; report: Check }>()
watch([() => doc.value.id, readonly, online], () => {
  preview.value = undefined
})
export function previewFor(id: string) {
  const last = preview.value
  if (!last || last.report.target !== id || last.flow.id !== doc.value.id || readonly.value) return
  if (differences(last.flow, exchange(doc.value, last.flow.engine ?? ''), id).length) return
  return last.report
}
export function reopenPreview(id: string) {
  const previous = previewFor(id)
  if (previous && preview.value) {
    active?.abort()
    versionContext.value = undefined
    inspectedFlow.value = preview.value.flow
    check.value = previous
    showCheck.value = true
  }
}
export function dismiss() {
  showCheck.value = false
  fixContext.value = undefined
  versionContext.value = undefined
  active?.abort()
}
type CheckIntent = 'inspect' | 'review' | 'run'
export const checkIntent = ref<CheckIntent>('inspect')

// A rejected change rolls back the control. Never take that rollback as
// permission to run the previous value. Only inspect the requested branch.
export function hasRejectedInput(target: string) {
  const rejected = activePage.value.rejected
  if (!rejected.size) return false
  const branch = upstream(doc.value, target)
  for (const [id, issue] of rejected) {
    if (!branch.has(issue.node)) continue
    const node = branchIndex(doc.value).byId.get(issue.node)
    if (!node || !parameterRows(node).some((row) => row.key === issue.key && row.allowed)) {
      rejected.delete(id)
      continue
    }
    jump(issue.node, issue.key)
    notify(tx('{0} · {1}，请修正或按 Esc 还原后再预检。', label(issue.key), issueText(issue)))
    return true
  }
  return false
}
export async function preflight(
  scope = 'train',
  target = doc.value.target,
  intent: CheckIntent = 'inspect',
) {
  if (readonly.value) return
  finishDraftInput()
  if (!online.value) {
    notify(tx('请先连接本机引擎'))
    return
  }
  if (scope === 'preview' && !canPreview.value) {
    notify(tx('当前引擎不支持数据预览'))
    return
  }
  if (!target) {
    notify(tx('请先选择要执行的训练任务'))
    return
  }
  if (scope === 'train' && hasRejectedInput(target)) return
  active?.abort()
  const request = (active = new AbortController())
  checkIntent.value = intent
  if (scope === 'preview') preview.value = undefined
  const service = snapshot.value.capabilities
  const flow = exchange(draft(), service.engine_version)
  const page = activePage.value.key
  const original = doc.value
  fixContext.value = undefined
  versionContext.value = undefined
  inspectedFlow.value = flow
  check.value = { id: '', scope, state: 'checking' }
  showCheck.value = true
  try {
    if (scope !== 'model') {
      const branch = upstream(flow, target)
      const features = snapshot.value.capabilities.features
      const incompatible = flow.nodes.find(
        (n) =>
          branch.has(n.id) &&
          ((n.kind === 'checkpoint' && !features.includes('training_sinks')) ||
            ('output.export_ema' in n.params && !fieldsFor(n)['output.export_ema']) ||
            ('sample.enabled' in n.params && !fieldsFor(n)['sample.enabled']) ||
            (!features.includes('prompt_sizes') &&
              Array.isArray(n.params['sample.prompts']) &&
              n.params['sample.prompts'].some((row) => typeof row !== 'string'))),
      )
      if (incompatible) {
        check.value = {
          id: '',
          scope,
          state: 'failed',
          error: {
            node: incompatible.id,
            message: tx(
              '当前引擎不支持{0}，请更新引擎后重新预检。',
              incompatible.kind === 'checkpoint'
                ? tx('独立续训检查点')
                : 'output.export_ema' in incompatible.params
                  ? tx('单独控制 EMA 导出')
                  : 'sample.enabled' in incompatible.params
                    ? tx('采样开关')
                    : tx('逐张设置采样尺寸'),
            ),
          },
        }
        return
      }
      for (const n of flow.nodes) {
        if (!branch.has(n.id)) continue
        const field = optionalSizeFields.find((key) => key in n.params && fieldsFor(n)[key]?.editorOnly)
        if (!field) continue
        check.value = {
          id: '',
          scope,
          state: 'failed',
          error: { message: sizeUpgrade(field), node: n.id, field },
        }
        return
      }
    }
    const data = await requestCheck(
      { flow: engineFlow(flow, service), target, scope },
      service,
      request.signal,
      (report) => {
        check.value = report
      },
    )
    if (request.signal.aborted) return
    if (
      scope === 'train' &&
      flow.engine &&
      service.engine_version &&
      flow.engine !== service.engine_version
    )
      versionContext.value = {
        id: data.id,
        page,
        service,
        source: flow.engine,
        reviewDefaults: intent === 'review',
      }
    if (data.error) data.error.message = dataIssue(data.error.message, data.error.port)
    if (
      scope === 'train' &&
      target === original.target &&
      ((data.state === 'failed' && data.error?.code === 'projection_conflict' && data.error.adjustment) ||
        (intent === 'inspect' && data.state === 'ready' && data.batch_offer && data.target === target))
    )
      fixContext.value = { original, page, service, report: data }
    check.value = data
    if (scope === 'preview' && data.state === 'ready' && data.examples?.length)
      preview.value = { flow, report: data }
    return data
  } catch (e) {
    if (!request.signal.aborted)
      check.value = {
        id: '',
        scope,
        state: 'failed',
        error: { message: errorMessage(e) },
      }
  } finally {
    if (active === request) active = undefined
  }
}
