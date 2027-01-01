<script setup lang="ts">
import { computed } from 'vue'
import { readonly } from '../flow/editor'
import { fieldsFor, switchSize } from '../flow/fields'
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

const props = defineProps<{ node: Block; disabled?: boolean; compact?: boolean }>()
const mode = computed(() => sizeKey(props.node.params))
const choices = [
  { key: resolutionKey, label: '分辨率' },
  { key: mpKey, label: 'MP' },
] as const
function hint(key: SizeKey) {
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
  <div class="size-mode" :class="{ compact }" role="group" aria-label="尺寸模式">
    <button
      v-for="choice in choices"
      :key="choice.key"
      type="button"
      :disabled="readonly || disabled"
      :aria-label="'按' + choice.label + '设置'"
      :aria-pressed="mode === choice.key"
      :title="hint(choice.key)"
      @click="switchSize(node, choice.key)"
    >
      {{ choice.label }}
    </button>
  </div>
</template>
<style scoped>
.size-mode {
  flex: none;
  display: inline-flex;
  padding: 2px;
  background: var(--raised);
  border: 1px solid var(--line);
  align-items: stretch;
  gap: 1px;
}
.size-mode button {
  display: block;
  min-height: 27px;
  padding: 0 9px;
  font-size: 12px;
  font-weight: 500;
  color: var(--muted);
  border: 0;
  white-space: nowrap;
}
.size-mode button:hover:not(:disabled) {
  color: var(--a);
  background: var(--tint-bg);
}
.size-mode button[aria-pressed='true'] {
  color: var(--a);
  background: var(--surface);
  font-weight: 600;
  box-shadow: 0 1px 2px color-mix(in srgb, var(--fg) 9%, transparent);
}
.size-mode.compact {
  border: 0;
  padding: 0;
  background: transparent;
}
.size-mode.compact button {
  min-height: 22px;
  padding: 0 5px;
  font-size: 11.5px;
}
</style>
