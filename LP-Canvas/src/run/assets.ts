import { tx } from '../i18n/core.ts'
import { computed, shallowRef, ref, watch, onScopeDispose } from 'vue'
import { api } from '../http'
import { online, snapshot } from '../client'
import { errorMessage } from '../format'
import { target, logs, tab, panel, editorVisible } from './state'
import { finished, type Report, type Artifact } from './protocol'
export const data = shallowRef<Report>()
export const error = ref(''),
  loading = ref(false)
export const images = computed(() => data.value?.samples ?? [])
export function fileUrl(run: string, item: Artifact) {
  return '/api/v1/runs/' + encodeURIComponent(run) + '/artifacts/' + encodeURIComponent(item.id)
}
export const lookup = (key: string, signal?: AbortSignal, checkFiles = true) =>
  api<Report>(
    '/runs/' +
      encodeURIComponent(key) +
      '/artifacts' +
      (checkFiles && snapshot.value.capabilities.features.includes('artifact_file_check')
        ? '?check_files=true'
        : ''),
    undefined,
    true,
    signal,
  )
let reading: AbortController | undefined
function cancelRead() {
  reading?.abort()
  reading = undefined
  loading.value = false
}
export async function loadAssets() {
  const run = target.value
  cancelRead()
  if (!run) return
  const request = (reading = new AbortController())
  const done = finished(run.status)
  // Never leave stale file actions visible after an unsuccessful check.
  if (done) data.value = undefined
  error.value = ''
  loading.value = true
  try {
    const signal = AbortSignal.any([request.signal, AbortSignal.timeout(15000)])
    const value = await lookup(run.id, signal, done && !!run.directory)
    if (reading === request && target.value?.id === run.id) data.value = value
  } catch (e) {
    if (reading === request) error.value = tx('无法读取产物，请刷新重试。{0}', errorMessage(e))
  } finally {
    if (reading === request) {
      loading.value = false
      reading = undefined
    }
  }
}
export function followAssets() {
  onScopeDispose(cancelRead)
  const fileView = computed(
    () => online.value && panel.value && editorVisible.value && ['产物', '样图'].includes(tab.value),
  )
  return watch(
    [
      () => target.value?.id,
      () => target.value?.status,
      () => logs.value.findLast((e) => e.event === 'sample')?.seq,
      () => target.value?.result,
      () => target.value?.directory,
      fileView,
    ],
    (
      [key, status, seq, result, directory, visible],
      [old, oldStatus, prev, prior, oldDirectory, wasVisible],
    ) => {
      if (old !== key) {
        cancelRead()
        data.value = undefined
        error.value = ''
      }
      if (!key || !status) return
      if (finished(status)) {
        const changed =
          key !== old || status !== oldStatus || result !== prior || directory !== oldDirectory
        if (visible && directory && (changed || !wasVisible)) {
          void loadAssets()
          return
        }
        // Keep the last checked subset when going back to metrics or the canvas.
        if (!changed) return
        cancelRead()
        if (result) {
          error.value = ''
          data.value = result
        } else if (status !== 'canceled') void loadAssets()
      } else if (!old || old !== key || (seq && prev !== seq)) void loadAssets()
    },
    { immediate: true },
  )
}
