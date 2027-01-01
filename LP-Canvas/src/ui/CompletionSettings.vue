<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { ref } from 'vue'
import { Bell } from '@lucide/vue'
import { noticeMode, setNoticeMode, type NoticeMode } from '../run/completion'
import { errorMessage } from '../format'
const choice = ref(noticeMode())
const busy = ref(false)
const error = ref('')
const modes = {
  get off() {
    return tx('关闭')
  },
  get sound() {
    return tx('提示音')
  },
  get system() {
    return tx('系统通知')
  },
} as const
async function select(mode: NoticeMode) {
  if (busy.value) return
  error.value = ''
  busy.value = true
  try {
    await setNoticeMode(mode)
    choice.value = mode
  } catch (e) {
    error.value = errorMessage(e)
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <section class="completion-settings" :aria-label="tx('训练结束提醒')">
    <div class="flex-row">
      <Bell :size="15" />
      <strong>{{ tx('训练结束提醒') }}</strong>
      <button
        v-for="(text, mode) in modes"
        :key="mode"
        class="outline"
        :aria-pressed="choice === mode"
        :disabled="busy"
        @click="select(mode)"
      >
        {{ text }}
      </button>
    </div>
    <small>
      {{ tx('训练完成、停止或失败时提醒。选择提示音时会试听一次。需要保持训练器或轻量监视窗口打开。') }}
    </small>
    <p v-if="error" role="alert" class="error">{{ error }}</p>
  </section>
</template>
<style scoped>
.completion-settings {
  border-block: 1px solid var(--line);
  padding: 14px 0;
}
.completion-settings .flex-row {
  flex-wrap: wrap;
  margin-bottom: 6px;
}
.completion-settings strong {
  margin-right: auto;
}
.completion-settings button[aria-pressed='true'] {
  background: var(--active);
  border-color: var(--a);
  color: var(--a);
}
</style>
