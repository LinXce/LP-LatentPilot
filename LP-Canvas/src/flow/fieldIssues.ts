import { tx } from '../i18n/core.ts'
import { notify } from '../notifications'
import { activePage, readonly } from './editor'
import type { PromptCell, Rejection } from './pages'
import { promptKey } from './promptRows'
import type { Block } from './types'

// An invalid edit belongs to its tab. A prompt list can have several
// independent invalid dimensions even though it is one workflow parameter.
function slot(id: string, key: string, part?: PromptCell) {
  return id + ':' + key + (part ? ':' + part.row + part.axis : '')
}
export function findIssue(id: string, key: string, part?: PromptCell) {
  if (readonly.value) return
  const issues = activePage.value.rejected
  if (part || key !== promptKey) return issues.get(slot(id, key, part))
  for (const issue of issues.values()) {
    if (issue.node === id && issue.key === key) return issue
  }
}
export function issueText({ part, message }: Rejection) {
  return part ? tx('第 {0} 张图片的{1}', part.row + 1, message) : message
}
export function rejection(n: Block, key: string, part?: PromptCell) {
  const issue = findIssue(n.id, key, part)
  if (issue) return issueText(issue)
}

// A keyboard focus ring alone is easy to miss after a pointer-triggered jump,
// especially for a disabled conflict. Mark the whole row in each visible editor.
const highlighted = new Map<string, { row: HTMLElement; timer: number }>()
export function locateRow(row: HTMLElement) {
  const surface = row.hasAttribute('data-param') ? 'canvas' : 'form'
  const prior = highlighted.get(surface)
  if (prior) {
    window.clearTimeout(prior.timer)
    delete prior.row.dataset.located
  }
  row.dataset.located = ''
  const timer = window.setTimeout(() => {
    delete row.dataset.located
    highlighted.delete(surface)
  }, 2600)
  highlighted.set(surface, { row, timer })
}

export function focusParameter(row: HTMLElement, id: string, key: string) {
  locateRow(row)
  const controls = row.querySelectorAll<HTMLElement>(
    '.control :is(input:not([type=hidden]),textarea,select,button,[tabindex]):not(:disabled)',
  )
  const target =
    [...controls].find((el) => el.id.endsWith('in-' + key) && el.getClientRects().length) ??
    [...controls].find((el) => el.getClientRects().length)
  if (!target) row.tabIndex = -1
  focusField(target ?? row, id, key)
}
// Restore the attempted text only in the editor the user can correct.
// The draft and the other views of this field keep the valid value.
export function focusField(el: HTMLElement | null, id: string, key: string) {
  if (!el) return
  const issue = findIssue(id, key)
  const selector = issue?.part
    ? '[data-prompt-cell="' + issue.part.row + issue.part.axis + '"]'
    : '[aria-invalid="true"]'
  const input = issue && el.closest('[data-parameter]')?.querySelector(selector)
  if (issue && (input instanceof HTMLInputElement || input instanceof HTMLTextAreaElement)) {
    input.value = issue.input
    input.focus({ preventScroll: true })
    input.select()
    if (issue.part) input.scrollIntoView({ block: 'center', behavior: 'instant' })
  } else el.focus({ preventScroll: true })
}
export function clearRejection(n: Block, key: string, part?: PromptCell) {
  if (!readonly.value) activePage.value.rejected.delete(slot(n.id, key, part))
}
export function rememberIssue(issue: Rejection) {
  activePage.value.rejected.set(slot(issue.node, issue.key, issue.part), issue)
}
export function rejectField(
  n: Block,
  key: string,
  message: string,
  input: string,
  part?: PromptCell,
  rateCell?: string,
) {
  if (readonly.value) return
  const issue = { node: n.id, key, message, previous: n.params[key], input, part, rateCell }
  rememberIssue(issue)
  notify(tx('{0}，已保留原值。请修正或按 Esc 还原。', issueText(issue)))
}
