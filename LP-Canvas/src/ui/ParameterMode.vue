<script setup lang="ts">
import { computed } from 'vue'
import { readonly } from '../flow/editor'
import { fieldsFor, switchDuration, switchSize } from '../flow/fields'
import { durationKey, durationValue, epochs, isDuration, steps, type DurationKey } from '../flow/duration'
import {
  sizeKey,
  resolutionKey,
  mpKey,
  alignedSide,
  rememberedMP,
  mpForSide,
  type SizeKey,
} from '../flow/size'
import type { Block } from '../flow/types'

const props = defineProps<{ node: Block; disabled?: boolean; compact?: boolean; duration?: boolean }>()
const mode = computed(() => (props.duration ? durationKey(props.node.params) : sizeKey(props.node.params)))
const choices = computed(() =>
  props.duration
    ? ([
        { key: steps, label: '步数' },
        { key: epochs, label: '轮次' },
      ] as const)
    : ([
        { key: resolutionKey, label: '分辨率' },
        { key: mpKey, label: 'MP' },
      ] as const),
)
function select(key: SizeKey | DurationKey) {
  if (isDuration(key)) switchDuration(props.node, key)
  else switchSize(props.node, key)
}
function hint(key: SizeKey | DurationKey) {
  if (isDuration(key)) {
    if (!fieldsFor(props.node)[key]) return '当前服务不支持此单位'
    if (key === mode.value) return key === steps ? '每次优化器更新计 1 步' : '完整遍历一次训练数据计 1 轮'
    return (
      '切换后使用 ' +
      durationValue(props.node, key, fieldsFor(props.node)) +
      (key === steps ? ' 步' : ' 轮')
    )
  }
  if (key === mode.value)
    return key === resolutionKey ? '按参考边长的平方限制像素数' : '直接限制总像素数，1 MP 为 100 万像素'
  const fields = fieldsFor(props.node)
  if (key === resolutionKey)
    return '切换后向下对齐到 ' + alignedSide(Number(props.node.params[mpKey]), fields[key]) + ' px'
  const side = Number(props.node.params[resolutionKey] ?? fields[resolutionKey].default)
  return '切换后使用 ' + (rememberedMP(props.node, side, fields) ?? mpForSide(side)) + ' MP'
}
</script>
<template>
  <div
    class="parameter-mode"
    :class="[duration ? 'duration-mode' : 'size-mode', { compact }]"
    role="group"
    :aria-label="duration ? '训练总量单位' : '尺寸模式'"
  >
    <button
      v-for="choice in choices"
      :key="choice.key"
      type="button"
      :disabled="readonly || disabled || !fieldsFor(node)[choice.key]"
      :aria-label="'按' + choice.label + '设置'"
      :aria-pressed="mode === choice.key"
      :title="hint(choice.key)"
      @click="select(choice.key)"
    >
      {{ choice.label }}
    </button>
  </div>
</template>
<style scoped>
.parameter-mode {
  flex: none;
  display: inline-flex;
  padding: 2px;
  background: var(--raised);
  border: 1px solid var(--line);
  align-items: stretch;
  gap: 1px;
}
.parameter-mode button {
  display: block;
  min-height: 27px;
  padding: 0 9px;
  font-size: 12px;
  font-weight: 500;
  color: var(--muted);
  border: 0;
  white-space: nowrap;
}
.parameter-mode button:hover:not(:disabled) {
  color: var(--a);
  background: var(--tint-bg);
}
.parameter-mode button[aria-pressed='true'] {
  color: var(--a);
  background: var(--surface);
  font-weight: 600;
  box-shadow: 0 1px 2px color-mix(in srgb, var(--fg) 9%, transparent);
}
.parameter-mode.compact {
  border: 0;
  padding: 0;
  background: transparent;
}
.parameter-mode.compact button {
  min-height: 22px;
  padding: 0 5px;
  font-size: 11.5px;
}
.duration-mode.compact button {
  padding-inline: 3px;
}
.duration-mode.compact button[aria-pressed='true'] {
  background: var(--klein);
  color: white;
}
</style>
