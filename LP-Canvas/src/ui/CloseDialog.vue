<script setup lang="ts">
import { computed, onMounted, ref, useId } from 'vue'
import { Activity, CircleAlert, PanelBottomClose } from '@lucide/vue'
import Modal from './Modal.vue'
import { closeShown, decideClose, type ClosePrompt } from '../desktop'

const props = defineProps<{ prompt: ClosePrompt }>()
const messageId = useId()
const cancel = ref<HTMLButtonElement>()
const unknown = computed(() => ['changed', 'unknown'].includes(props.prompt.status))
const heading = computed(() => {
  if (props.prompt.status === 'changed') return '原来的服务已更换'
  if (unknown.value) return '暂时无法确认任务状态'
  if (props.prompt.status === 'stopping') return '本机服务正在退出'
  return props.prompt.running ? '还有任务正在执行' : '队列中还有任务'
})
const explanation = computed(() => {
  if (unknown.value) return '仅关闭窗口不会发出停止请求。可先取消并核对本机服务。'
  if (props.prompt.status === 'stopping') return '关闭窗口不会改变服务的退出进度。'
  if (props.prompt.status === 'paused')
    return props.prompt.running
      ? '当前任务会继续执行。恢复队列后才会启动新任务。'
      : '关窗后队列仍会暂停。恢复队列后，任务才会开始。'
  return '关窗后任务会在后台继续。重新打开启动器可查看进度。'
})
onMounted(() => {
  cancel.value?.focus({ preventScroll: true })
  closeShown(props.prompt.id)
})
</script>
<template>
  <Modal
    title="关闭窗口"
    hide-minimize
    class="close-dialog"
    :aria-describedby="messageId"
    @close="decideClose('cancel')"
  >
    <div :id="messageId">
      <div class="close-heading" :class="{ unavailable: unknown }">
        <component :is="unknown ? CircleAlert : Activity" :size="21" />
        <h2>{{ heading }}</h2>
      </div>
      <div class="queue-summary" v-if="!unknown">
        <span>
          执行中
          <strong>{{ prompt.running }}</strong>
        </span>
        <span>
          排队
          <strong>{{ prompt.queued }}</strong>
        </span>
        <span v-if="prompt.status === 'paused'" class="paused">队列已暂停</span>
      </div>
      <p>{{ explanation }}</p>
      <p v-if="!unknown && prompt.status !== 'stopping'" class="tray-hint">
        最小化后可在托盘查看进度，双击图标返回画布。
      </p>
    </div>
    <template #footer>
      <button type="button" ref="cancel" class="outline" autofocus @click="decideClose('cancel')">
        取消
      </button>
      <span class="grow" />
      <button type="button" class="outline" @click="decideClose('accept')">仅关闭窗口</button>
      <button type="button" class="primary" @click="decideClose('tray')">
        <PanelBottomClose :size="16" />
        最小化到托盘
      </button>
    </template>
  </Modal>
</template>
<style scoped>
.modal.close-dialog {
  width: min(92vw, 475px);
}
.close-dialog :deep(.modal-content) {
  padding: 22px 23px;
}
.close-dialog :deep(footer) {
  flex-wrap: wrap;
  gap: 8px;
}
.close-heading,
.queue-summary,
.queue-summary span {
  display: flex;
  align-items: center;
  gap: 9px;
}
.close-heading {
  color: var(--a);
}
.close-heading h2 {
  font: 650 17px/1.5 var(--sans);
  color: var(--fg);
  margin: 0;
}
.close-heading.unavailable,
.queue-summary .paused {
  color: var(--warn);
}
.queue-summary {
  flex-wrap: wrap;
  column-gap: 20px;
  margin: 13px 0;
  padding: 9px 12px;
  color: var(--muted);
  background: var(--raised);
  border-left: 3px solid var(--a);
}
.queue-summary strong {
  font: 600 18px/1.4 var(--mono);
  color: var(--a);
}
.close-dialog p {
  margin: 10px 0 0;
  line-height: 1.7;
  text-wrap: balance;
}
.close-dialog p.tray-hint {
  color: var(--muted);
  font-size: 12px;
  margin-top: 4px;
}
.close-dialog button:focus-visible {
  outline-offset: -4px;
}
@media (pointer: coarse) {
  .modal.close-dialog :deep(button) {
    min-width: 44px;
    min-height: 44px;
  }
}
@media (max-width: 430px) {
  .modal.close-dialog :deep(footer) {
    display: grid;
    grid-template-columns: 1fr 1fr;
  }
  .close-dialog .grow {
    display: none;
  }
  .close-dialog .primary {
    grid-column: 1 / -1;
  }
}
</style>
