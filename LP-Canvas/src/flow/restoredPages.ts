import { tx } from '../i18n/core.ts'
import { watch } from 'vue'
import { api, online, snapshot, notify } from '../client'
import { activePage, doc, openPage, pages, readonly, restoredSession, view, viewport } from './editor'
import { readWorkflow } from './graph'
import { modified, type Binding } from './pages'

// An Agent may have edited a saved file while Canvas was closed. Read only
// the active tab, once on its first visit. Never replace drafts, a pending
// field edit, a task snapshot, or the exact state parked for a live worker.
export function checkRestoredPages() {
  if (restoredSession) return
  const pending = new WeakSet(pages.value.filter((p) => p.binding && !modified(p)))
  watch(
    [activePage, online, readonly],
    async ([page, ready, inspecting], _, cleanup) => {
      const binding = page.binding
      if (
        !ready ||
        inspecting ||
        !binding ||
        !pending.has(page) ||
        !snapshot.value.capabilities.features.includes('workflow_files')
      )
        return
      if (page.saving || modified(page, doc.value)) return
      const request = new AbortController()
      cleanup(() => request.abort())
      try {
        const latest = await api<Binding & { kind: string; payload: unknown }>(
          '/library/' + binding.id,
          undefined,
          true,
          AbortSignal.any([request.signal, AbortSignal.timeout(15000)]),
        )
        if (
          request.signal.aborted ||
          page !== activePage.value ||
          page.binding !== binding ||
          readonly.value
        )
          return
        pending.delete(page)
        if (latest.kind !== 'workflow' || latest.id !== binding.id || latest.revision <= binding.revision)
          return
        if (
          page.saving ||
          modified(page, doc.value) ||
          page.undo.length ||
          page.redo.length ||
          document.activeElement?.matches('input,textarea,[contenteditable=true]') ||
          document.querySelector('dialog[open]')
        )
          return
        const flow = readWorkflow(JSON.stringify(latest.payload))
        openPage({ ...flow, view: view.value, viewport: viewport.value }, latest)
        notify(tx('已载入「{0}」的最新保存版本', flow.name))
      } catch {
        // Missing or disconnected storage must never discard the local copy.
        if (!request.signal.aborted) notify(tx('暂时无法核对工作流文件，已保留本机页签'))
      }
    },
    { immediate: true },
  )
}
