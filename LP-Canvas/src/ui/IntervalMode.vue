<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { readonly } from '../flow/editor'
import { switchInterval } from '../flow/fields'
import type { IntervalState } from '../flow/intervals'
import type { Block } from '../flow/types'
import ModeButtons from './ModeButtons.vue'
const props = defineProps<{ node: Block; interval: IntervalState; compact?: boolean; disabled?: boolean }>()
const choices = computed(
  () =>
    [
      { key: 'steps', label: tx('步数'), hint: tx('仅按优化器更新次数触发') },
      { key: 'epochs', label: tx('轮次'), hint: tx('仅在整轮结束时触发') },
      {
        key: 'both',
        label: tx('同时'),
        hint: tx('分别设置步数和轮次，任一条件满足即触发，重合时只执行一次'),
      },
    ] as const,
)
</script>
<template>
  <ModeButtons
    class="interval-mode"
    :title="interval.title"
    :choices="choices"
    :active="interval.mode"
    :compact="compact"
    :disabled="readonly || disabled"
    @choose="switchInterval(props.node, $event)"
  />
</template>
<style scoped>
.interval-mode:not(.compact) {
  display: flex;
  flex: auto;
}
.interval-mode:not(.compact) :deep(button) {
  flex: 1;
  padding-inline: 6px;
}
.interval-mode.compact :deep(button) {
  min-width: 36px;
  padding-inline: 2px;
}
</style>
