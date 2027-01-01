<script setup lang="ts">
import { computed } from 'vue'
import { tx } from '../i18n/core.ts'
import { plusKey, plusEnabled, nextPlusRatio } from '../flow/adapterMode'
import { commitField, fieldInput, fieldKeydown, rejection, togglePlus } from '../flow/fields'
import { label } from '../flow/labels'
import type { Block, Field, Value } from '../flow/types'

const props = defineProps<{
  node: Block
  field: Field
  value: Value
  id: string
  disabled: boolean
  compact?: boolean
}>()
const emit = defineEmits<{ focus: [] }>()
const on = computed(() => plusEnabled(props.value))
</script>
<template>
  <div class="lora-plus" :class="{ compact }" @focusin="emit('focus')">
    <button
      type="button"
      role="switch"
      :aria-label="tx('启用 LoRA+')"
      :aria-checked="on"
      :aria-controls="id"
      :title="
        on ? tx('关闭 LoRA+，保留当前倍率') : tx('启用 LoRA+，上投影学习率 × {0}', nextPlusRatio(node))
      "
      :disabled="disabled"
      @click="togglePlus(node)"
    >
      <i class="toggle" :class="{ on }" aria-hidden="true" />
      LoRA+
    </button>
    <label v-show="on" :for="id">Up ×</label>
    <input
      v-show="on"
      :id="id"
      :aria-label="label(plusKey)"
      :value="value"
      :disabled="disabled || !on"
      type="number"
      step="any"
      :min="field.minimum ?? undefined"
      :max="field.maximum ?? undefined"
      :title="rejection(node, plusKey) || tx('倍率设为 1 时关闭 LoRA+')"
      :aria-invalid="!!rejection(node, plusKey)"
      @input="fieldInput($event, node, plusKey, value)"
      @keydown="fieldKeydown($event, node, plusKey, value)"
      @change="commitField(node, plusKey, $event)"
    />
    <span v-if="!on && !compact">{{ tx('关闭') }}</span>
  </div>
</template>
<style scoped>
.lora-plus {
  display: flex;
  align-items: center;
  min-width: 0;
  gap: 8px;
  width: 100%;
  color: var(--muted);
}
.lora-plus button {
  display: inline-flex;
  align-items: center;
  flex: none;
  padding: 0 5px 0 0;
  min-height: 30px;
  gap: 6px;
  color: var(--fg);
  font: inherit;
  white-space: nowrap;
}
.lora-plus button[aria-checked='true'] {
  color: var(--a);
}
.lora-plus span,
.lora-plus label {
  margin-left: auto;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.lora-plus input {
  flex: 1;
  min-width: 0;
  max-width: 120px;
}
.lora-plus.compact {
  gap: 3px;
}
.compact button {
  min-height: 24px;
  padding: 0;
  gap: 5px;
}
.compact label {
  font-size: 12px;
  cursor: pointer;
}
.compact input {
  font: inherit;
  font-weight: 550;
  text-align: right;
  padding: 1px 3px;
  width: 0;
  height: 24px;
  color: var(--fg);
  background: transparent;
  border: 1px solid transparent;
  appearance: textfield;
}
.compact input::-webkit-inner-spin-button {
  appearance: none;
}
.compact input:focus {
  background: var(--surface);
  border-color: var(--line);
}
</style>
