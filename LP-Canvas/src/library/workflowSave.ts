import { tx } from '../i18n/core.ts'
import { errorMessage } from '../format'
import { shallowRef } from 'vue'
import { api, ApiError } from '../http'
import { notify } from '../notifications'
import { activePage, closePage, markSaved, pageDraft, readonly } from '../flow/editor'
import { id, readWorkflow } from '../flow/graph'
import { modified, type Page } from '../flow/pages'
import { archiveDraft } from '../flow/storage'
import { available, type Draft, type Summary } from './state'

export const saveForm = shallowRef<Draft>()
export const closingPage = shallowRef<Page>()

export function requestClose(page: Page) {
  if (page.saving || readonly.value) return
  if (!modified(page)) closePage(page)
  else closingPage.value = page
}

function accepted(page: Page, before: ReturnType<typeof pageDraft>, row: Summary, close: boolean) {
  markSaved(page, before, row, { ...before, name: row.name })
  if (close && !modified(page)) closePage(page)
  notify(tx('已保存「{0}」{1}', row.name, modified(page) ? tx('，仍有新修改待保存') : ''))
}

export function workflowForm(page: Page, asCopy = false, close = false, notice = ''): Draft {
  const current = pageDraft(page)
  const payload = asCopy ? { ...current, id: id() } : current
  return {
    kind: 'workflow',
    payload,
    name: asCopy ? tx('{0} 副本', current.name.slice(0, 114)) : current.name.slice(0, 120),
    saveAs: asCopy,
    notice,
    onStored: (row) => accepted(page, payload, row, close),
  }
}

export async function saveWorkflow(asCopy = false, page = activePage.value, close = false) {
  if (readonly.value || page.saving || saveForm.value) return
  closingPage.value = undefined
  if (!available.value) {
    if (archiveDraft(pageDraft(page), page.key))
      notify(tx('工作流库未连接，已备份到最近草稿。连接后请再保存到工作流库。'))
    return
  }
  if (!page.binding || asCopy) {
    saveForm.value = workflowForm(page, asCopy, close)
    return
  }
  const before = pageDraft(page)
  page.saving = true
  try {
    const row = await api<Summary>(
      '/library/save',
      {
        kind: 'workflow',
        name: before.name,
        payload: readWorkflow(JSON.stringify(before)),
        ...page.binding,
      },
      true,
      AbortSignal.timeout(15000),
    )
    page.saving = false
    accepted(page, before, row, close)
  } catch (err) {
    if (
      err instanceof ApiError &&
      err.status === 409 &&
      page === activePage.value &&
      !readonly.value &&
      !document.querySelector('dialog[open]')
    ) {
      saveForm.value = workflowForm(
        page,
        true,
        close,
        tx('{0}。原条目未被覆盖，可改名保存副本。', err.message),
      )
    } else {
      // A preflight dialog can cover the status bar. Let its save action
      // show the same failure without reading a transient global toast.
      const message = tx('「{0}」保存失败，已保留修改。{1}', before.name, errorMessage(err))
      notify(message)
      return message
    }
  } finally {
    page.saving = false
  }
}
