<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onMounted, ref, useId } from 'vue'
import { Activity, CircleAlert, PanelBottomClose } from '@lucide/vue'
import Modal from './Modal.vue'
import { closeShown, decideClose, type ClosePrompt } from '../desktop'

const props = defineProps<{ prompt: ClosePrompt }>()
const messageId = useId()
const cancel = ref<HTMLButtonElement>()
const detached = computed(() => ['changed', 'offline'].includes(props.prompt.status))
const operation = computed(() => props.prompt.status === 'operation')
const heading = computed(() => {
  if (props.prompt.status === 'changed') return tx('原来的服务已更换')
  if (props.prompt.status === 'offline') return tx('本机服务已停止')
  if (operation.value) return tx('正在{0}', tx(props.prompt.names))
  return props.prompt.running ? tx('还有任务正在执行') : tx('队列中还有任务')
})
const explanation = computed(() => {
  if (detached.value) return tx('此窗口已失去连接。关闭它不会停止其他服务。')
  if (operation.value)
    return tx('退出会停止当前操作，未完成的进度可能丢失。所有连接本机服务的窗口都会断开。')
  const running = props.prompt.running ? tx('退出会请求正常停止训练，尽量保存检查点。') : ''
  const queued = props.prompt.queued ? tx('排队任务会保留，下次启动后需手动恢复队列。') : ''
  return tx('{0}所有连接本机服务的窗口都会断开。', running + queued)
})
onMounted(() => {
  cancel.value?.focus({ preventScroll: true })
  closeShown(props.prompt.id)
})
</script>
<template>
  <Modal
    :title="detached ? tx('关闭失效窗口') : tx('退出应用和服务')"
    hide-minimize
    class="close-dialog"
    :aria-describedby="messageId"
    @close="decideClose('cancel')"
  >
    <div :id="messageId">
      <div class="close-heading" :class="{ unavailable: detached }">
        <component :is="detached ? CircleAlert : Activity" :size="21" />
        <h2>{{ heading }}</h2>
      </div>
      <div class="queue-summary summary-strip" v-if="!detached && !operation">
        <span>
          {{ tx('执行中') }}
          <strong>{{ prompt.running }}</strong>
        </span>
        <span>
          {{ tx('排队') }}
          <strong>{{ prompt.queued }}</strong>
        </span>
        <span v-if="prompt.status === 'paused'" class="paused">{{ tx('队列已暂停') }}</span>
      </div>
      <p v-if="prompt.names && !operation" class="job-names">{{ prompt.names }}</p>
      <p>{{ explanation }}</p>
      <p v-if="!detached" class="tray-hint">
        {{
          tx(
            '{0}双击托盘图标返回画布。',
            operation
              ? tx('最小化后当前操作会继续。')
              : prompt.running
                ? tx('最小化后训练会继续。')
                : tx('最小化不会改变队列状态。'),
          )
        }}
      </p>
    </div>
    <template #footer>
      <button type="button" ref="cancel" class="outline" autofocus @click="decideClose('cancel')">
        {{ tx('取消') }}
      </button>
      <span class="grow" />
      <button v-if="detached" type="button" class="outline" @click="decideClose('detach')">
        {{ tx('关闭失效窗口') }}
      </button>
      <template v-else>
        <button type="button" class="danger" @click="decideClose('shutdown')">
          {{ tx('停止并退出') }}
        </button>
        <button type="button" class="primary" @click="decideClose('tray')">
          <PanelBottomClose :size="16" />
          {{ tx('最小化到托盘') }}
        </button>
      </template>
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
}
.queue-summary strong {
  font: 600 18px/1.4 var(--sans);
  color: var(--a);
}
.close-dialog p {
  margin: 10px 0 0;
  line-height: 1.7;
  text-wrap: balance;
}
.close-dialog .job-names {
  font-weight: 550;
  overflow-wrap: anywhere;
  text-wrap: wrap;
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
