import { ref, shallowRef } from 'vue'
import type { Workflow, Issue, Params, Origin } from './types'
import { api, notify, online, snapshot } from '../client'
import { doc, readonly } from './editor'
import { exchange } from './documents'

export interface Plan {
  examples: number
  batches: number
  steps_per_epoch: number
  total_steps: number
  total_epochs: number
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
  image_files: number
  unique_images: number
  unique_captions: number
  duplicate_files: number
  longest_caption_chars: number
  examples_per_subset: number[]
  buckets: { width: number; height: number; examples: number }[]
}
export type CheckState = 'checking' | 'failed' | 'ready' | 'download' | 'blocked'
export interface Check {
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
  models?: ModelInfo
  dataset?: Dataset
  estimates?: { trainable: number; estimated_device_bytes: number }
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
let job = 0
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
  if (!target) {
    notify('请先选择要执行的训练任务')
    return
  }
  const current = ++job
  const flow = exchange(doc.value, snapshot.value.capabilities.engine_version)
  checkedFlow.value = flow
  check.value = { id: '', scope, state: 'checking' }
  showCheck.value = true
  try {
    const { id } = await api<{ id: string }>('/checks', { flow, target, scope })
    while (current === job) {
      const data = await api<Check>('/checks/' + id)
      if (current !== job) return
      check.value = data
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
