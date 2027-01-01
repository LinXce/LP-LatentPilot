<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { CircleAlert, CircleCheck, Clock, ArrowRight } from '@lucide/vue'
import { snapshot } from '../client'
import { data, loading, error } from './assets'
import { paused, tab, lost } from './state'
import { finished, type Run } from './protocol'
import { fileProblem, runNotice, resultFiles } from './resultInfo'
const props = defineProps<{ run: Run }>()
const ended = computed(() => finished(props.run.status))
const issue = computed(
  () =>
    ['failed', 'interrupted'].includes(props.run.status) ||
    (ended.value &&
      !!(
        error.value ||
        data.value?.issues?.length ||
        data.value?.metrics?.sample_errors ||
        fileProblem(data.value)
      )),
)
const message = computed(() => {
  if (lost.value && !ended.value) return tx('连接中断，任务状态待确认。恢复后会重新读取进度。')
  if (ended.value && !props.run.error && error.value) return error.value
  if (
    ended.value &&
    !props.run.error &&
    loading.value &&
    (!data.value || data.value.integrity === 'pending')
  )
    return tx('正在读取本次训练结果…')
  return runNotice(props.run, data.value, paused.value)
})
const attachments = computed(() => resultFiles(data.value, props.run.plan.total_steps))
const inspectOutput = computed(
  () =>
    Boolean(attachments.value.resume || attachments.value.weight) ||
    ['succeeded', 'stopped', 'interrupted'].includes(props.run.status),
)
const history = computed(() => snapshot.value.capabilities.features.includes('history'))
</script>
<template>
  <div v-if="message" class="run-advice" :class="{ problem: issue }" role="status">
    <component
      :is="issue ? CircleAlert : run.status === 'succeeded' ? CircleCheck : Clock"
      :size="15"
      aria-hidden="true"
    />
    <span>{{ message }}</span>
    <div v-if="ended" class="run-choices">
      <button v-if="issue" @click="tab = '日志'">{{ tx('查看日志') }}</button>
      <button v-if="data?.samples?.length" @click="tab = '样图'">{{ tx('查看样图') }}</button>
      <button
        v-if="
          history &&
          (issue || run.status === 'canceled' || (run.status === 'stopped' && !attachments.resume))
        "
        @click="tab = '快照'"
      >
        {{ tx('查看快照') }}
      </button>
      <button class="outline" v-if="inspectOutput" @click="tab = '产物'" :disabled="loading && !data">
        {{ run.status !== 'succeeded' && attachments.resume ? tx('查看保存点') : tx('查看产物') }}
        <ArrowRight :size="14" />
      </button>
    </div>
  </div>
</template>
<style scoped>
.run-advice {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px 8px;
  padding: 8px 12px;
  background: var(--tint-bg);
  border-radius: var(--radius);
  color: var(--a);
  font-size: 13px;
  line-height: 1.55;
}
.run-advice.problem {
  background: var(--warn-bg);
  color: var(--warn);
}
.run-advice > span {
  flex: 1 1 150px;
  min-width: 0;
  overflow-wrap: anywhere;
  user-select: text;
}
.run-advice > svg {
  flex: none;
}
.run-choices {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-left: auto;
}
.run-choices button {
  font-size: 12px;
  color: var(--a);
  padding: 4px 7px;
}
</style>
