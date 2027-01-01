import { tx } from '../i18n/core.ts'
import { computed, ref, watch } from 'vue'
import { activeCount, lost, paused } from '../run/state'
import { refresh } from '../run/monitor'
import { busy, canSubmit, enqueue, issue, pending } from '../run/submission'
import { check, checkExpired, dismiss, preflight, showCheck } from '../flow/preflight'
import { connecting, notify, online, snapshot } from '../client'
import { activePage, doc, readonly } from '../flow/editor'
import { finishDraftInput } from '../flow/draftInput'
import { closePrompt, serviceClosing } from '../desktop'
import { chosen } from './setup'

export const runBlocked = computed(() => {
  if (readonly.value) return tx('历史快照只读')
  if (!chosen.value) return tx('请先选择一个训练任务')
  if (connecting.value || !online.value) return tx('请先连接本机引擎')
  if (!canSubmit.value) return tx('当前引擎不支持提交训练')
  if (busy.value) return tx('正在提交训练')
  if (pending.value) return tx('请先在底栏重试上次提交，避免重复训练')
  if (closePrompt.value || serviceClosing.value) return tx('正在退出')
  return ''
})

// Keep the one-click action local to this invocation. A later check, manual
// retry or approval of a model download must never inherit it.
export async function preflightAndRun() {
  if (runBlocked.value || showCheck.value) return
  finishDraftInput()
  const page = activePage.value.key
  const flow = doc.value
  const service = snapshot.value.capabilities
  const result = await preflight('train', flow.target, 'run')
  if (!result || !showCheck.value || result !== check.value || result.state !== 'ready') return
  if (page !== activePage.value.key || flow !== doc.value || service !== snapshot.value.capabilities) {
    dismiss()
    notify(tx('工作流、训练目标或引擎已变化，已取消自动运行。请重新预检。'))
    return
  }
  if (!runBlocked.value && !checkExpired()) await enqueue()
}

export function usePreflightSubmit() {
  const approved = ref(false)
  const expired = ref(false)
  const notice = computed(() => {
    if (
      !canSubmit.value ||
      check.value?.scope !== 'train' ||
      !['ready', 'download'].includes(check.value.state)
    )
      return ''
    if (pending.value && !busy.value)
      return tx('上次提交结果未知。请返回画布，用底栏的「重试提交」核实原任务。')
    if (expired.value) return tx('预检已过期。重新预检会核对文件和参数，完成后再确认入队。')
    if (lost.value) return tx('暂时无法确认队列状态。请检查本机服务。')
    const count = activeCount.value ? tx('已有 {0} 个未完成的任务。', activeCount.value) : ''
    if (paused.value) return tx('{0}队列已暂停。本次提交会排队，恢复队列后才会开始。', count)
    return count ? tx('{0}本次提交会加入队列。', count) : ''
  })
  // Treat consent as part of this check alone. No background countdown or
  // refresh loop. Recheck the deadline on click after a suspended background tab.
  watch(
    check,
    (report, _, cleanup) => {
      approved.value = false
      expired.value = false
      issue.value = ''
      if (report?.scope !== 'train' || !['ready', 'download'].includes(report.state)) return
      if (canSubmit.value) void refresh()
      if (typeof report.expires !== 'number') return
      const remaining = report.expires * 1000 - Date.now()
      if (remaining <= 0) {
        expired.value = true
        return
      }
      const timer = window.setTimeout(() => {
        expired.value = true
      }, remaining)
      cleanup(() => window.clearTimeout(timer))
    },
    { immediate: true },
  )
  function submit() {
    if (pending.value || busy.value || !canSubmit.value || check.value?.scope !== 'train') return
    if (checkExpired()) {
      expired.value = true
      return
    }
    if (check.value.state === 'download' && approved.value) void enqueue(true)
    else if (check.value.state === 'ready') void enqueue()
  }
  function repeat() {
    if (!busy.value && !pending.value) void preflight()
  }
  return { approved, expired, notice, submit, repeat }
}
