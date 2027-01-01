import { waitForVisibility } from '../visibility'
import { dataIssue } from './dataNames'
import { upstream } from './graph'
import { engineFlow } from './outputLinks'
import { fieldsFor } from './fields'
import { mpKey, mpUpgrade } from './size'
import { computed, ref, shallowRef, watch } from 'vue'
import type { Workflow, Issue, Params, Origin } from './types'
import { api, notify, online, snapshot } from '../client'
import { doc, draft, readonly } from './editor'
import { differences, exchange } from './documents'

export interface Plan {
  examples: number
  batches: number
  steps_per_epoch: number
  warmup_steps?: number
  total_steps: number
  total_epochs: number
  batch_counts?: { size: number; batches: number }[]
  batch_min?: number
  batch_max?: number
  exposure?: number
  dropped?: number
  peak_tokens?: number
  validation_files?: number
}
export interface TokenStats {
  source_maximum?: number
  context_floor?: number
  template_suffix?: number
  minimum: number
  median: number
  p95: number
  maximum: number
  average: number
  count: number
  empty: number
  limit: number
  bins: { from: number; to: number; files: number }[]
}
interface ModelInfo {
  files: Record<string, string[]>
  origins: Record<string, string[]>
  missing: string[]
  sizes: Record<string, number>
  revision: string
  repo: string
  offline: boolean
  download_bytes: number
  remaining_bytes: number
}
interface Dataset {
  resolutions?: { width: number; height: number; files: number }[]
  resolution_count?: number
  image_files: number
  training_files?: number
  validation_files?: number
  validation_examples?: number
  unique_images: number
  unique_captions: number
  duplicate_files: number
  longest_caption_chars: number
  examples_per_subset: number[]
  buckets: { width: number; height: number; examples: number }[]
}
export type CheckState = 'checking' | 'failed' | 'ready' | 'download' | 'blocked'
export interface Check {
  examples?: {
    name: string
    jpeg: string
    prompt: string
    bucket: [number, number]
    size: [number, number]
    repeats: number
    weight: number
    flip: boolean
    alpha_mask: boolean
    validation?: boolean
  }[]
  id: string
  state: CheckState
  scope: string
  expires?: number
  target?: string
  progress?: { bytes: number; total: number; file: string }
  reason?: string
  error?: Issue
  start_step?: number
  initial?: { mode: 'state' | 'weights'; origin?: Origin }
  plan?: Plan
  token_stats?: TokenStats | { unavailable: string }
  plan_pending?: string
  models?: ModelInfo
  dataset?: Dataset
  estimates?: {
    trainable: number
    estimated_device_bytes?: number
    budget_device_bytes?: number
    resident_model_bytes?: number
    reserve_bytes?: number
    training_device_bytes?: number
    activation_device_bytes?: number
    checkpoint_host_bytes?: number
    offloaded_blocks?: number
    projection_host_bytes?: number
    optimizer_host_bytes?: number
    gradient_host_bytes?: number
    update_batch_bytes?: number
    conditioning_host_bytes?: number
    groups?: {
      index: number
      targets: number
      rank: number
      alpha: number
      learning_rate: number
      trainable: number
    }[]
  }
  targets?: number
  preview?: string
  signature?: string
  native?: string
  sources?: Record<string, string>
  effective?: Record<string, Params>
}
export const check = shallowRef<Check>(),
  checkedFlow = shallowRef<Workflow>()
export const showCheck = ref(false),
  importDialog = ref(false)
export const canPreview = computed(() => {
  const features = snapshot.value.capabilities.features
  return online.value && features.includes('checks') && features.includes('preview')
})
let job = 0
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
    job++
    checkedFlow.value = preview.value.flow
    check.value = previous
    showCheck.value = true
  }
}
export function dismiss() {
  showCheck.value = false
  job++
}
export async function preflight(scope = 'train', target = doc.value.target) {
  if (readonly.value) return
  if (!online.value) {
    notify('请先连接本机引擎')
    return
  }
  if (scope === 'preview' && !canPreview.value) {
    notify('当前引擎不支持数据预览')
    return
  }
  if (!target) {
    notify('请先选择要执行的训练任务')
    return
  }
  const current = ++job
  if (scope === 'preview') preview.value = undefined
  const flow = exchange(draft(), snapshot.value.capabilities.engine_version)
  checkedFlow.value = flow
  check.value = { id: '', scope, state: 'checking' }
  showCheck.value = true
  try {
    if (scope !== 'model') {
      const branch = upstream(flow, target)
      const unsupported = flow.nodes.find(
        (n) => branch.has(n.id) && mpKey in n.params && fieldsFor(n)[mpKey]?.editorOnly,
      )
      if (unsupported) {
        check.value = {
          id: '',
          scope,
          state: 'failed',
          error: { message: mpUpgrade, node: unsupported.id, field: mpKey },
        }
        return
      }
    }
    const { id } = await api<{ id: string }>('/checks', {
      flow: engineFlow(flow, snapshot.value.capabilities),
      target,
      scope,
    })
    while (current === job) {
      if (document.hidden) await waitForVisibility()
      if (current !== job) return
      const data = await api<Check>('/checks/' + id)
      if (current !== job) return
      if (data.error) data.error.message = dataIssue(data.error.message, data.error.port)
      check.value = data
      if (scope === 'preview' && data.state === 'ready' && data.examples?.length)
        preview.value = { flow, report: data }
      if (data.state !== 'checking') return
      await new Promise((done) => setTimeout(done, 450))
    }
  } catch (e) {
    if (current === job)
      check.value = {
        id: '',
        scope,
        state: 'failed',
        error: { message: e instanceof Error ? e.message : String(e) },
      }
  }
}
export function bytes(n: number) {
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
  let k = 0
  while (n >= 1024 && k < units.length - 1) {
    n /= 1024
    k++
  }
  return n.toLocaleString('zh-CN', { maximumFractionDigits: 2 }) + ' ' + units[k]
}
