import { computed, ref, watch } from 'vue'
import { activeCount, busy, canSubmit, enqueue, issue, lost, paused, pending, refresh } from '../run/state'
import { check, preflight } from '../flow/preflight'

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
      return '上次提交结果未知。请返回画布，用底栏的「重试提交」核实原任务。'
    if (expired.value) return '预检已过期。重新预检会核对文件和参数，完成后再确认入队。'
    if (lost.value) return '暂时无法确认队列状态。请检查本机服务。'
    const count = activeCount.value ? `已有 ${activeCount.value} 个未完成的任务。` : ''
    if (paused.value) return count + '队列已暂停。本次提交会排队，恢复队列后才会开始。'
    return count ? count + '本次提交会加入队列。' : ''
  })
  function isExpired() {
    const expires = check.value?.expires
    return typeof expires === 'number' && Date.now() >= expires * 1000
  }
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
      if (!report.expires) return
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
    if (isExpired()) {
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
