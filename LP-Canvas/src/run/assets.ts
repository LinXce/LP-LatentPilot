import { computed, shallowRef, ref, watch } from 'vue'
import { api } from '../client'
import { target, logs } from './state'
import { finished, type Report, type Artifact } from './protocol'
export const data = shallowRef<Report>()
export const error = ref(''),
  loading = ref(false)
export const images = computed(() => data.value?.samples ?? [])
export function fileUrl(run: string, item: Artifact) {
  return '/api/v1/runs/' + encodeURIComponent(run) + '/artifacts/' + encodeURIComponent(item.id)
}
export const lookup = (key: string, signal?: AbortSignal) =>
  api<Report>('/runs/' + encodeURIComponent(key) + '/artifacts', undefined, true, signal)
let attempt = 0
export async function loadAssets() {
  const run = target.value,
    id = ++attempt
  if (!run) {
    loading.value = false
    return
  }
  error.value = ''
  loading.value = true
  try {
    const value = await lookup(run.id)
    if (id === attempt && target.value?.id === run.id) data.value = value
  } catch (e) {
    if (id === attempt) error.value = String(e)
  } finally {
    if (id === attempt) loading.value = false
  }
}
export function followAssets() {
  return watch(
    [
      () => target.value?.id,
      () => target.value?.status,
      () => logs.value.findLast((e) => e.event === 'sample')?.seq,
      () => target.value?.result,
    ],
    ([key, status, seq, result], [old, , prev]) => {
      if (old !== key) {
        data.value = undefined
        error.value = ''
        attempt++
        loading.value = false
      }
      if (!key || !status) return
      if (finished(status)) {
        if (result) {
          attempt++
          loading.value = false
          error.value = ''
          data.value = result
        } else if (status !== 'canceled') void loadAssets()
      } else if (!old || old !== key || (seq && prev !== seq)) void loadAssets()
    },
    { immediate: true },
  )
}
