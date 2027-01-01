import { tx, messageMap } from '../../i18n/core.ts'
import { computed, ref, shallowRef, watch, onMounted, onScopeDispose } from 'vue'
import { errorMessage } from '../../format'
import { updateRoots } from '../../client'
import { request, useOperation, parts, type Part, type SavedModel, type ScannedModel } from './access'

export const sources: Record<string, string> = messageMap({
  auto: '自动测速',
  hf: 'Hugging Face 官方',
  mirror: 'HF 镜像',
  ms: '魔搭 ModelScope',
})
export const phases: Record<string, string> = messageMap({
  prepare: '准备中',
  probe: '正在测试三个下载源',
  download: '下载中',
  verify: '正在校验文件',
  inspect: '正在核对训练所需分件',
})
type Option = { code: string; label: string; bytes: number; repositories: string[] }
type Base = { id: string; name: string; parts: Record<Part, Option[]> }
type Request = {
  base: string
  source: string
  folder: string
  parts: Record<Part, string>
  local: Partial<Record<Part, string>>
}
type Summary = {
  name: string
  folder: string
  proof: string
  complete: boolean
  free: number
  offline: boolean
  total: number
  remaining: number
  files: {
    part: Part
    path: string
    status: string
    bytes: number
    remaining: number
    filename?: string
    repository?: string
  }[]
}
export type Progress = {
  status: 'idle' | 'running' | 'paused' | 'complete' | 'failed'
  phase?: string
  job?: string
  source?: string
  file?: string
  done?: number
  speed?: number
  total?: number
  name?: string
  folder?: string
  error?: string
  item?: SavedModel
  request?: Request
  rates?: { source: string; rate: number; error?: string }[]
}
export function useDownload(initial: ScannedModel | undefined, lock: (value: boolean) => void) {
  const { busy, error, run } = useOperation(lock)
  const catalog = shallowRef<Base[]>([])
  const fallback = ref('')
  const input = ref<Request>({
    base: '',
    source: 'auto',
    folder: '',
    parts: {} as Request['parts'],
    local: {},
  })
  const base = computed(() => catalog.value.find((b) => b.id === input.value.base))
  const plan = shallowRef<Summary>()
  const progress = shallowRef<Progress>()
  const running = computed(() => progress.value?.status === 'running')
  const checking = ref(false)
  const waiting = computed(() =>
    parts.filter((p) => input.value.parts[p] === 'local' && !input.value.local[p]),
  )
  const picked = computed(() =>
    parts.some((p) => input.value.parts[p] && !['skip', 'local'].includes(input.value.parts[p])),
  )
  const stopping = ref(false)
  const editing = ref(true)
  const previewError = ref('')
  const allow = computed(
    () =>
      !!plan.value &&
      !checking.value &&
      plan.value.remaining <= plan.value.free &&
      !(plan.value.offline && plan.value.files.some((f) => ['partial', 'new'].includes(f.status))),
  )
  const percent = computed(() =>
    Math.min(100, (100 * (progress.value?.done ?? 0)) / (progress.value?.total || 1)),
  )
  let generation = 0,
    disposed = false,
    delay = 0,
    pollTimer = 0
  function selectBase(key: string, preset?: ScannedModel) {
    const model = catalog.value.find((b) => b.id === key)
    if (!model) return
    const codes = {} as Request['parts'],
      local: Request['local'] = {}
    for (const part of parts) {
      const value = preset?.params['model.' + part]
      if (typeof value === 'string' && !preset?.missing.includes(part)) local[part] = value
      codes[part] =
        preset && !preset.missing.includes(part) ? 'local' : (model.parts[part][0]?.code ?? 'local')
    }
    input.value = { ...input.value, base: key, parts: codes, local }
  }
  function preview() {
    const stamp = ++generation
    clearTimeout(delay)
    plan.value = undefined
    previewError.value = ''
    checking.value = false
    if (!editing.value || !base.value || waiting.value.length || !picked.value) return
    checking.value = true
    delay = window.setTimeout(async () => {
      try {
        const result = await request<Summary>('preview-download', input.value)
        if (!disposed && stamp === generation) plan.value = result
      } catch (e) {
        if (stamp === generation) previewError.value = errorMessage(e)
      } finally {
        if (stamp === generation) checking.value = false
      }
    }, 150)
  }
  watch([input, editing], preview, { deep: true, flush: 'sync' })
  function schedule() {
    clearTimeout(pollTimer)
    if (!disposed && running.value) pollTimer = window.setTimeout(poll, 850)
  }
  async function poll() {
    try {
      const state = await request<Progress>('download')
      if (disposed) return
      progress.value = state
      error.value = ''
      if (!running.value) stopping.value = false
      if (state.status === 'complete') await updateRoots()
    } catch (e) {
      error.value = errorMessage(e)
    } finally {
      schedule()
    }
  }
  function start() {
    const confirmed = plan.value
    if (!confirmed || !allow.value) return
    void run(tx('正在提交下载'), async () => {
      progress.value = await request<Progress>('download', { ...input.value, proof: confirmed.proof })
      editing.value = false
      stopping.value = false
      schedule()
    }).then(() => {
      if (error.value) preview()
    })
  }
  function pause() {
    stopping.value = true
    void request<Progress>('pause', { job: progress.value?.job }).catch((e) => {
      error.value = errorMessage(e)
      stopping.value = false
    })
  }
  function edit() {
    if (running.value) return
    if (progress.value?.request) input.value = structuredClone(progress.value.request)
    progress.value = undefined
    editing.value = true
    error.value = ''
    preview()
  }
  function init() {
    void run(tx('正在读取可用分件'), async () => {
      const [list, state] = await Promise.all([
        request<{ bases: Base[]; folder: string }>('packages'),
        request<Progress>('download'),
      ])
      if (disposed) return
      catalog.value = list.bases
      fallback.value = list.folder
      selectBase(initial?.id ?? list.bases[0].id, initial)
      if (
        state.status === 'running' ||
        (!initial && ['paused', 'failed'].includes(state.status) && state.request)
      ) {
        progress.value = state
        editing.value = false
        schedule()
      }
    })
  }
  onMounted(init)
  onScopeDispose(() => {
    disposed = true
    generation++
    clearTimeout(delay)
    clearTimeout(pollTimer)
  })
  return {
    catalog,
    fallback,
    base,
    input,
    progress,
    plan,
    checking,
    waiting,
    picked,
    previewError,
    editing,
    running,
    stopping,
    allow,
    busy,
    error,
    percent,
    selectBase,
    start,
    pause,
    edit,
    init,
    preview,
  }
}
