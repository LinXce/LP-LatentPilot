<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { online } from '../client'
import Modal from '../ui/Modal.vue'
import { target, actionPending, lost } from './state'
import { control } from './monitor'
import { currentStep, finished, statuses, type Run } from './protocol'
const props = defineProps<{ requested: Run }>()
const emit = defineEmits<{ close: [] }>()
// Keep the user's original intent and job identity. A queued cancellation
// must never silently turn into a stop if the dispatcher starts the job.
const cancel = computed(() => props.requested.status === 'queued')
const changed = computed(() => {
  if (!online.value || lost.value) return tx('暂时无法确认任务状态，请在连接恢复后重新核对。')
  const row = target.value
  if (!row || row.id !== props.requested.id) return tx('正在查看的任务已改变，请返回队列重新选择。')
  if (finished(row.status) || ['stopping', 'verifying'].includes(row.status))
    return tx('任务状态已变更为「{0}」，无需再次操作。', statuses[row.status])
  if (cancel.value && row.status !== 'queued')
    return tx('任务已启动，取消排队已失效。训练会继续，如需停止请返回队列选择「正常停止」。')
  if (!cancel.value && row.status === 'queued') return tx('任务状态已改变，请返回队列重新核对。')
  return ''
})
async function accept() {
  if (actionPending.value || changed.value) return
  await control(props.requested, cancel.value ? 'cancel' : 'stop')
  emit('close')
}
</script>
<template>
  <Modal
    :title="cancel ? tx('取消排队') : tx('请求正常停止')"
    class="task-control"
    :close-locked="actionPending"
    @close="emit('close')"
  >
    <p class="task-name">{{ requested.name }} · {{ requested.id.slice(0, 7) }}</p>
    <p v-if="actionPending" role="status">{{ tx('正在提交请求，请稍候…') }}</p>
    <p v-else-if="changed" role="alert" class="warning">{{ changed }}</p>
    <p v-else-if="cancel">{{ tx('仅取消尚未启动的本次任务。若已启动，需要重新确认停止。') }}</p>
    <template v-else>
      <p v-if="target?.plan.pending">{{ tx('正在准备模型，尚未开始更新。') }}</p>
      <p v-else-if="target">
        {{ tx('已更新 {0} / {1} 步', currentStep(target), target.plan.total_steps) }}
      </p>
      <p>
        {{
          tx(
            '引擎将在安全边界停止，尽量保存已完成的更新。首次更新前停止不会生成保存点。其他任务仍将按队列执行。',
          )
        }}
      </p>
    </template>
    <template #footer>
      <button autofocus :disabled="actionPending" @click="emit('close')">{{ tx('返回') }}</button>
      <button class="danger" :disabled="actionPending || !!changed" @click="accept">
        {{ cancel ? tx('确认取消排队') : tx('确认停止训练') }}
      </button>
    </template>
  </Modal>
</template>
<style scoped>
.task-name {
  font-weight: 600;
  overflow-wrap: anywhere;
  user-select: text;
}
</style>
