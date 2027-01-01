<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, watch } from 'vue'
import { CircleCheck, Info, TriangleAlert, X } from '@lucide/vue'
import { connecting, online, snapshot, toast } from '../client'
import { motion } from '../theme'
import { dismissOutside } from './menuDismiss'

const props = defineProps<{ source?: string; readonly?: boolean; hasTarget?: boolean }>()
const emit = defineEmits<{ review: [] }>()
const current = computed(() => snapshot.value.capabilities.engine_version)
const versions = computed(() =>
  props.source && props.source !== current.value
    ? tx(
        '来源引擎 {0} · {1} {2}',
        props.source,
        online.value ? tx('当前引擎') : tx('离线目录'),
        current.value,
      )
    : '',
)
const impact = computed(() => tx('未指定的参数使用当前引擎的默认值，可能与原来不同。'))
const unavailable = computed(() => {
  if (props.readonly) return tx('历史快照只读。选择「复制为新工作流」后可预检并更新版本记录。')
  if (!online.value || connecting.value || !snapshot.value.capabilities.features.includes('checks'))
    return tx('连接支持预检的本机引擎后，可核对默认值并更新版本记录。')
  if (!props.hasTarget) return tx('先选择一个训练任务，再预检并更新版本记录。')
  return ''
})
const guidance = computed(
  () => unavailable.value || tx('「预检」通过后，在「生效参数」核对「引擎默认」项，再更新版本记录。'),
)
const root = ref<HTMLElement>()
const trigger = ref<HTMLButtonElement>()
const opened = ref(false)
// A temporary message should stay readable while its details are open.
const reading = ref('')
const message = computed(() => toast.value || reading.value)
const hint = computed(() =>
  [versions.value && [versions.value, impact.value, guidance.value].join('\n'), message.value]
    .filter(Boolean)
    .join('\n'),
)

function close() {
  opened.value = false
  reading.value = ''
}
function collapse() {
  close()
  trigger.value?.focus({ preventScroll: true })
}
function review() {
  if (unavailable.value) return
  collapse()
  emit('review')
}
function toggle() {
  if (opened.value) return close()
  reading.value = toast.value
  opened.value = true
}
function dismiss() {
  close()
  toast.value = ''
}
watch(opened, (visible, _, cleanup) => {
  if (visible) cleanup(dismissOutside(root, close))
})
watch(versions, close)
watch(toast, (value) => {
  if (value && opened.value) reading.value = value
})
</script>
<template>
  <div
    ref="root"
    class="status-space"
    @keydown="opened && $event.stopPropagation()"
    @keydown.esc.stop="opened ? collapse() : dismiss()"
  >
    <button
      v-if="hint"
      ref="trigger"
      type="button"
      class="status-trigger"
      :aria-expanded="opened"
      :aria-label="hint"
      :title="opened ? undefined : hint"
      @click="toggle"
    >
      <span v-if="versions" class="compat-message">
        <TriangleAlert :size="14" />
        <span class="warning-label">
          <span>{{ tx('参数默认值可能不同') }}</span>
          <span v-if="!unavailable" class="warning-action">{{ tx('，请先预检') }}</span>
        </span>
      </span>
      <span v-if="message" class="toast" role="status">
        <Info :size="14" />
        <span class="status-text">{{ message }}</span>
      </span>
    </button>
    <button
      v-if="message"
      class="clear-message"
      :aria-label="tx('关闭消息')"
      :title="tx('关闭消息')"
      @click="dismiss"
    >
      <X :size="14" />
    </button>
    <Transition name="feedback" :css="motion">
      <section v-if="opened" class="message-details" :aria-label="tx('状态栏消息')">
        <header>
          <strong>{{ tx('状态栏消息') }}</strong>
          <button :aria-label="tx('收起消息')" @click="collapse">
            <X :size="15" />
          </button>
        </header>
        <p v-if="versions" class="version-details">
          <TriangleAlert :size="16" />
          <span class="version-copy">
            <strong>{{ versions }}</strong>
            {{ impact }}
            <br />
            {{ guidance }}
            <button v-if="!unavailable" class="outline review-defaults" @click="review">
              <CircleCheck :size="15" />
              {{ tx('预检并核对默认值') }}
            </button>
          </span>
        </p>
        <p v-if="message">
          <Info :size="16" />
          {{ message }}
        </p>
      </section>
    </Transition>
  </div>
</template>
<style scoped>
.status-space {
  container: messages / inline-size;
  display: flex;
  align-items: center;
  min-width: 0;
  flex: 1;
}
.status-space:has(.status-trigger) {
  min-width: 86px;
}
.status-trigger {
  min-width: 0;
  padding: 0;
  height: 28px;
  font-size: 12px;
  gap: 0;
}
.status-trigger[aria-expanded='true'] {
  background: var(--raised);
}
.status-space .compat-message,
.status-space .toast {
  height: 100%;
  min-width: 0;
  padding: 0 7px;
}
.compat-message {
  color: var(--warn);
  background: var(--warn-bg);
}
.status-space .status-text {
  display: block;
  overflow: hidden;
  text-overflow: ellipsis;
}
.status-space .warning-label {
  gap: 0;
  flex-shrink: 0;
}
.status-trigger:has(.toast) .compat-message {
  flex-shrink: 0;
}
.toast {
  color: var(--fg);
}
.toast svg {
  color: var(--a);
}
.clear-message {
  flex: none;
  width: 26px;
  height: 28px;
  padding: 0;
}
.message-details {
  position: absolute;
  bottom: calc(100% + 6px);
  right: 8px;
  width: min(420px, calc(100% - 16px));
  max-height: min(45dvh, 380px);
  overflow: auto;
  overscroll-behavior: contain;
  white-space: normal;
  overflow-wrap: anywhere;
  color: var(--fg);
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius-menu);
  box-shadow: var(--shadow-pop);
  font-size: 13px;
  line-height: 1.6;
}
.message-details header,
.message-details p {
  display: flex;
  gap: 8px;
  margin: 0;
  padding: 12px 16px;
}
.message-details header {
  align-items: center;
  justify-content: space-between;
  padding-block: 4px;
  background: var(--panel);
}
.message-details p {
  border-top: 1px solid var(--line);
}
.message-details p > svg {
  margin-top: 2px;
}
.version-details > svg,
.version-details strong {
  color: var(--warn);
}
.version-copy .review-defaults {
  display: flex;
  margin-top: 9px;
  padding: 5px 10px;
  font-size: 13px;
  border-color: var(--border);
}
.version-details strong {
  display: block;
  word-break: keep-all;
  margin-bottom: 4px;
}
.status-space .version-copy {
  display: block;
  min-width: 0;
  white-space: normal;
}
@container messages (max-width: 318px) {
  .status-trigger:has(.toast) .warning-action {
    display: none;
  }
}
@container messages (max-width: 258px) {
  .status-trigger:has(.toast) .warning-label {
    display: none;
  }
}
@container messages (max-width: 210px) {
  .status-space .warning-action {
    display: none;
  }
}
@container messages (max-width: 145px) {
  .status-space .warning-label,
  .status-trigger:has(.compat-message) .status-text {
    display: none;
  }
}
@container messages (max-width: 110px) {
  .status-space .status-text {
    display: none;
  }
  .status-space .compat-message,
  .status-space .toast {
    padding-inline: 5px;
  }
}
</style>
