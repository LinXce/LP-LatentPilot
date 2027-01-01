import { tx, messageMap } from '../../i18n/core.ts'
import { computed, onScopeDispose, ref, shallowRef, watch } from 'vue'
import { snapshot, updateRoots } from '../../client'
import { errorMessage } from '../../format'
import type { Item } from '../state'
import { request, useOperation } from './access'

const formats = [
  {
    id: 'int8',
    name: 'INT8',
    get note() {
      return tx('逐行缩放，保留原通道。适合常规训练。')
    },
  },
  {
    id: 'int8_convrot',
    name: 'INT8 ConvRot',
    get note() {
      return tx('分组旋转，与 MOSS 高值通道分离互斥。')
    },
  },
  {
    id: 'fp8',
    name: 'FP8 E4M3',
    get note() {
      return tx('本训练器逐行缩放，不支持 INT8 算子。')
    },
  },
  {
    id: 'w6a8',
    name: 'W6A8 ConvRot',
    get note() {
      return tx('六位分组，比 INT8 更小。使用 BF16 加速。')
    },
  },
  {
    id: 'nvfp4',
    name: 'NVFP4',
    get note() {
      return tx('实验 · 文件更小，精度损失较大。')
    },
  },
] as const
type Mode = (typeof formats)[number]['id']
type Component = 'transformer' | 'text_encoder'
type Options = {
  id: string
  revision: number
  index: number
  mode: Mode
  folder: string
  component?: Component
}
type Preview = {
  base: string
  name: string
  request: Options
  proof: string
  source: Record<string, number>
  preserved?: Record<string, number>
  protected?: string[]
  precision: string
  path: string
  shards: number
  count: number
  matrices: number
  input_bytes: number
  output_bytes: number
  free_bytes: number
  sufficient: boolean
  exists: boolean
}
type Progress = {
  request?: Options
  status: 'idle' | 'running' | 'complete' | 'failed' | 'canceled'
  job?: string
  phase?: string
  name?: string
  path?: string
  done?: number
  total?: number
  matrices?: number
  error?: string
  warning?: string
  item?: { id: string; name: string }
  relative_rmse?: number
  samples?: number
}
export const phases: Record<string, string> = messageMap({
  starting: '正在准备本地底模',
  converting: '正在量化投影',
  verifying: '正在回读文件',
  saving: '正在加入模型库',
  canceling: '正在取消',
  canceled: '已取消，原文件未变更',
  complete: '副本已保存',
  failed: '未完成量化',
})

export function useQuantize(
  props: { item?: Item; index: number; showProgress: boolean },
  lock: (value: boolean) => void,
  follow: (job: string) => void,
) {
  const { busy, error, run } = useOperation(lock)
  const component = ref<Component>('transformer')
  const textModes = computed(() => snapshot.value.capabilities.text_quantization_modes ?? [])
  const supportsText = computed(() => formats.some((o) => textModes.value.includes(o.id)))
  watch(
    supportsText,
    (available) => {
      if (!available) component.value = 'transformer'
    },
    { flush: 'sync' },
  )
  const choices = computed(() => {
    if (component.value === 'text_encoder') {
      return formats
        .filter((option) => textModes.value.includes(option.id))
        .map((option) => ({
          ...option,
          note: {
            int8: tx('逐行缩放，保留原通道。'),
            int8_convrot: tx('先按 256 通道旋转，再逐行缩放。'),
            fp8: tx('FP8 存储，使用 BF16 编码文本。'),
            w6a8: tx('六位分组，使用 BF16 编码文本。'),
            nvfp4: option.note,
          }[option.id],
        }))
    }
    // The initial copy API predates format negotiation.
    const supported = snapshot.value.capabilities.quantization_modes ?? ['int8', 'int8_convrot', 'fp8']
    return formats.filter((item) => supported.includes(item.id))
  })
  const mode = ref<Mode>('int8')
  watch(
    choices,
    (list) => {
      if (list.length && !list.some((x) => x.id === mode.value)) mode.value = list[0]!.id
    },
    { immediate: true, flush: 'sync' },
  )
  const folder = ref('')
  const index = ref(props.index)
  const editing = ref(false)
  const plan = shallowRef<Preview>()
  const progress = shallowRef<Progress>()
  const checking = ref(false)
  const previewError = ref('')
  const disconnected = ref(false)
  const serial = ref(0)
  const running = computed(() => progress.value?.status === 'running')
  const percent = computed(() =>
    Math.min(100, (100 * (progress.value?.done ?? 0)) / (progress.value?.total || 1)),
  )
  const input = computed<Options | undefined>(() =>
    props.item && choices.value.length > 0
      ? {
          id: props.item.id,
          revision: props.item.revision,
          index: index.value,
          mode: mode.value,
          folder: folder.value,
          ...(component.value === 'text_encoder' ? { component: component.value } : {}),
        }
      : undefined,
  )
  const allowed = computed(
    () => !busy.value && !checking.value && editing.value && !!plan.value?.sufficient && !plan.value.exists,
  )
  let timer = 0,
    generation = 0,
    disposed = false
  onScopeDispose(() => {
    disposed = true
    generation++
    window.clearTimeout(timer)
  })
  watch(
    [editing, input, serial],
    ([active, body], _, cleanup) => {
      let obsolete = false
      plan.value = undefined
      previewError.value = ''
      checking.value = false
      if (!active || !body) return
      checking.value = true
      const t = window.setTimeout(async () => {
        try {
          const result = await request<Preview>('preview-quantize', body)
          if (
            (result.request.component ?? 'transformer') !== (body.component ?? 'transformer') ||
            result.request.mode !== body.mode ||
            result.request.id !== body.id ||
            result.request.revision !== body.revision ||
            result.request.index !== body.index ||
            result.request.folder !== body.folder
          )
            throw Error(tx('预览与当前量化选项不一致，请重新核对'))
          if (!obsolete) plan.value = result
        } catch (e) {
          if (!obsolete) previewError.value = errorMessage(e)
        } finally {
          if (!obsolete) checking.value = false
        }
      }, 100)
      cleanup(() => {
        obsolete = true
        window.clearTimeout(t)
      })
    },
    { flush: 'sync' },
  )
  function edit() {
    generation++
    window.clearTimeout(timer)
    progress.value = undefined
    error.value = ''
    disconnected.value = false
    editing.value = true
    serial.value++
  }
  async function show(value: Progress) {
    if (disposed) return
    disconnected.value = false
    progress.value = value
    editing.value = false
    if (value.status === 'running') {
      if (value.job) follow(value.job)
      timer = window.setTimeout(() => void refresh(), 850)
    } else if (value.item) {
      try {
        await updateRoots()
      } catch (e) {
        error.value = errorMessage(e)
      }
    }
  }
  async function refresh(first = false) {
    window.clearTimeout(timer)
    const id = ++generation
    try {
      const state = await request<Progress>('quantize')
      if (disposed || id !== generation) return
      error.value = ''
      const same =
        state.request &&
        input.value &&
        state.request.id === input.value.id &&
        state.request.index === input.value.index &&
        state.request.revision === input.value.revision &&
        state.request.mode === mode.value &&
        (state.request.component ?? 'transformer') === component.value &&
        state.request.folder === folder.value
      if (
        state.status === 'idle' ||
        (state.status !== 'running' && ((first && !props.showProgress) || (editing.value && !same)))
      )
        edit()
      else await show(state)
    } catch (e) {
      if (disposed || id !== generation) return
      error.value = errorMessage(e)
      disconnected.value = true
    }
  }
  function start() {
    const p = plan.value
    if (!p || !allowed.value) return
    return run(tx('正在核对底模'), async () => {
      try {
        await show(await request<Progress>('quantize', { ...p.request, proof: p.proof }))
      } catch (e) {
        // A dropped reply can still mean the service accepted the job.
        // Read back its state before enabling a second POST.
        disconnected.value = true
        serial.value++
        throw e
      }
    })
  }
  function cancel() {
    const job = progress.value?.job
    if (!job || !running.value) return
    return run(tx('正在取消'), async () => {
      window.clearTimeout(timer)
      generation++
      try {
        await show(await request<Progress>('quantize/cancel', { job }))
      } catch (e) {
        disconnected.value = true
        throw e
      }
    })
  }
  void refresh(true)
  return {
    component,
    supportsText,
    choices,
    mode,
    folder,
    index,
    editing,
    plan,
    progress,
    busy,
    error,
    checking,
    disconnected,
    previewError,
    running,
    percent,
    allowed,
    start,
    cancel,
    edit,
    refresh,
  }
}
