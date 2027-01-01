import { onScopeDispose, ref, watch } from 'vue'
import { api, updateRoots } from '../../client'
import { errorMessage } from '../../format'
import type { Params } from '../../flow/types'
import type { Progress } from './download'

export type ModelTool = 'scan' | 'comfy' | 'repair' | 'download'
export const partNames = {
  transformer: '主模型 DiT',
  text_encoder: '文本编码器',
  vae: 'VAE',
  tokenizer: '分词器',
}
export type Part = keyof typeof partNames
export const parts = Object.keys(partNames) as Part[]
export type ScannedModel = {
  id: string
  name: string
  proof?: string
  params: Params
  shared?: boolean
  error?: string
  missing: Part[]
  incompatible?: Part[]
  parts: { kind: Part; precision: string; files: string[] }[]
}
export type SavedModel = { name: string; id: string; created: boolean }
export type ScanLayout = {
  detected: string[]
  external: { kind: string; path: string; ref: string; preferred: boolean; unavailable?: boolean }[]
  warnings: string[]
}
export type Selection = { refs: string[]; warnings: string[] }
export type Gap = {
  source: string
  old: string
  file: boolean
  suggested?: string
  models: string[]
  workflows: string[]
  presets: string[]
  new?: string
}
export type Repair = { proof: string; items: Gap[]; warnings: string[] }
export function request<T>(route: string, body?: unknown) {
  return api<T>('/models/' + route, body, false)
}

// Ask once when the library becomes visible. Only an active transfer needs a timer.
export function useModelActivity(visible: () => boolean, completed: (item: SavedModel) => void) {
  const label = ref('')
  let following = ''
  function follow(job = '') {
    following = job
  }
  watch(
    visible,
    (active, _, cleanup) => {
      label.value = ''
      if (!active) return
      let timer = 0,
        disposed = false
      cleanup(() => {
        disposed = true
        clearTimeout(timer)
      })
      async function check() {
        try {
          const state = await request<Progress>('download')
          if (disposed) return
          if (state.status === 'running') {
            follow(state.job)
            label.value = '下载中 ' + Math.floor(((state.done ?? 0) * 100) / (state.total || 1)) + '%'
            timer = window.setTimeout(check, 1700)
            return
          }
          label.value = state.status === 'paused' ? '已暂停' : state.status === 'failed' ? '未完成' : ''
          if (following && state.job === following && state.status === 'complete' && state.item) {
            await updateRoots()
            if (!disposed) completed(state.item)
          }
          if (!disposed) follow()
        } catch {
          label.value = ''
        }
      }
      void check()
    },
    { immediate: true },
  )
  return { label, follow }
}
export function useOperation(set: (busy: boolean) => void) {
  const busy = ref(''),
    error = ref('')
  let disposed = false
  onScopeDispose(() => {
    disposed = true
    set(false)
  })
  async function run(label: string, task: () => Promise<void>) {
    if (busy.value || disposed) return
    error.value = ''
    busy.value = label
    set(true)
    try {
      await task()
    } catch (e) {
      error.value = errorMessage(e)
    } finally {
      busy.value = ''
      if (!disposed) set(false)
    }
  }
  return { busy, error, run }
}
