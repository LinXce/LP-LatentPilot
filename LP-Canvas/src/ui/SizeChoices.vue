<script setup lang="ts">
import { computed } from 'vue'
import { Check } from '@lucide/vue'
import { tx } from '../i18n/core'
import { setField } from '../flow/fields'
import { multiKey, stepKey, sizeUpgrade } from '../flow/size'
import type { Block, Field, Value } from '../flow/types'

const props = defineProps<{
  node: Block
  name: typeof multiKey | typeof stepKey
  field: Field
  value: Value
  disabled: boolean
}>()
const stride = computed(() => props.field.multiple_of || 1)
const multi = computed(() => props.name === multiKey)
const sides = computed(() => (Array.isArray(props.value) ? (props.value as number[]) : []))
const presets = computed(() =>
  multi.value
    ? [512, 768, 1024, 1280].filter((s) => s % stride.value === 0)
    : [0, 16, 32, 64, 128].filter((s) => s === 0 || (s > stride.value && s % stride.value === 0)),
)
function active(n: number) {
  return multi.value ? sides.value.includes(n) : n === props.value
}
function toggle(n: number) {
  if (!multi.value) return setField(props.node, stepKey, n || undefined)
  const values = sides.value
  const next = values.includes(n) ? values.filter((v) => v !== n) : [...values, n]
  if (next.length) setField(props.node, multiKey, next)
}
</script>
<template>
  <div
    class="size-options"
    :class="{ 'size-presets': multi }"
    role="group"
    :aria-label="multi ? tx('常用分辨率') : tx('分桶步长')"
  >
    <button
      v-for="n in presets"
      :key="n"
      type="button"
      :aria-pressed="active(n)"
      :disabled="disabled || (multi && active(n) && sides.length === 1)"
      @click="toggle(n)"
    >
      <Check v-if="active(n)" :size="12" aria-hidden="true" />
      {{ n || tx('自动（{0} px）', stride) }}
    </button>
  </div>
  <small class="size-guide warning" v-if="field.editorOnly && (multi || value)">
    {{ sizeUpgrade(name) }}
  </small>
  <small class="size-guide" v-else-if="multi">
    {{ tx('每档用空格或逗号分隔，相同尺寸自动合并。') }}
    {{ tx('每张训练图最多生成 {0} 份，不放大小图。', sides.length) }}
  </small>
  <small class="size-guide" v-else>
    {{ tx('0 跟随底模步长 {0} px。步长越大，通常分桶越少。', stride) }}
  </small>
</template>
<style scoped>
.size-options {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
  margin-top: 7px;
}
.size-options button {
  display: inline-flex;
  gap: 3px;
  padding: 0 7px;
  min-height: 26px;
  font-size: 12px;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--surface);
  color: var(--muted);
}
.size-options.size-presets {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(52px, 1fr));
}
.size-presets button {
  padding-inline: 2px;
}
.size-options button[aria-pressed='true'],
.size-options button:enabled:hover {
  color: var(--a);
  background: var(--raised);
  border-color: var(--a);
}
.size-options button:focus-visible {
  outline: 2px solid var(--a);
  outline-offset: 1px;
}
.size-guide {
  display: block;
  font-size: 12px;
  line-height: 1.5;
  margin-top: 6px;
  color: var(--muted);
}
</style>
