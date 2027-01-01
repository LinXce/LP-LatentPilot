import { tx } from '../i18n/core.ts'
import { computed, shallowRef, watch, type Ref } from 'vue'
import { api, notify, online, snapshot } from '../client'
import { readWorkflow } from './graph'
import type { Workflow } from './types'

export const draftFilesAvailable = computed(
  () => online.value && snapshot.value.capabilities.features.includes('workflow_files'),
)
const queue = new Map<string, Workflow>()
let writing = false
let warned = false

// Keep the immediate offline cache. Coalesce background file writes, even if the local disk is slow.
export function queueDraft(key: string, flow: Workflow) {
  if (!draftFilesAvailable.value || !/^[0-9a-f]{32}$/.test(key)) return
  queue.set(key, flow)
  if (!writing) void flush()
}

async function flush() {
  writing = true
  while (queue.size && draftFilesAvailable.value) {
    const [key, flow] = queue.entries().next().value!
    queue.delete(key)
    try {
      await api('/workflow-drafts', { key, flow }, false, AbortSignal.timeout(8000))
      warned = false
    } catch {
      if (!warned) notify(tx('未能写入恢复文件，本窗口仍使用本地草稿。请及时保存工作流。'))
      warned = true
    }
  }
  queue.clear()
  writing = false
}

type Entry = { key: string; name: string; updated: number }

export function useDraftFiles(show: Ref<boolean>, local: Ref<Entry[]>) {
  const files = shallowRef<Entry[]>([])
  watch(
    [show, draftFilesAvailable],
    async ([visible, connected], _, cleanup) => {
      files.value = []
      if (!visible || !connected) return
      const controller = new AbortController()
      cleanup(() => controller.abort())
      try {
        const data = await api<{ items: Entry[] }>('/workflow-drafts', undefined, true, controller.signal)
        if (!controller.signal.aborted) files.value = data.items
      } catch {
        // Offline browser copies remain accessible if the service goes away.
      }
    },
    { immediate: true },
  )
  return computed(() => {
    const merged = new Map(local.value.map((row) => [row.key.split('.').at(-1), row]))
    for (const row of files.value) {
      const cached = merged.get(row.key)
      if (!cached || cached.updated < row.updated) merged.set(row.key, { ...row, key: 'file:' + row.key })
    }
    return [...merged.values()].sort((a, b) => b.updated - a.updated)
  })
}

export async function loadDraftFile(key: string, signal: AbortSignal) {
  const data = await api<Workflow>('/workflow-drafts/' + key.slice(5), undefined, true, signal)
  return readWorkflow(JSON.stringify(data))
}
