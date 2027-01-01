<script setup lang="ts">
import { computed } from 'vue'
import SizeMode from './SizeMode.vue'
import { isSize, mpKey } from '../flow/size'
import { catalogFor, commitField } from '../flow/fields'
import { computeConflicts } from '../flow/conditional'
import { current, readonly, select } from '../flow/editor'
import { display, label, megapixels } from '../flow/labels'
import type { Block, Field } from '../flow/types'
const props = defineProps<{ node: Block; name: string; field: Field }>()
defineEmits<{ open: [] }>()
const value = computed(() => props.node.params[props.name] ?? props.field.default)
const blocked = computed(() =>
  props.name === 'runtime.compute_mode'
    ? computeConflicts(catalogFor(props.node), props.node.params)
    : undefined,
)
function focus() {
  if (current.value?.id !== props.node.id) select(props.node.id)
}
function blur(event: KeyboardEvent) {
  ;(event.target as HTMLElement).blur()
}
</script>
<template>
  <div class="prop inline-setting">
    <SizeMode v-if="isSize(name)" :node="node" compact />
    <button v-if="isSize(name)" class="size-hint" :title="field.detail" @click="$emit('open')">
      {{ name === mpKey ? (field.editorOnly ? '旧服务' : '上限') : '≈' + megapixels(Number(value)) }}
    </button>
    <button v-else :title="field.detail" @click="$emit('open')">
      {{ label(name) }}
    </button>
    <select
      v-if="field.choices.length"
      :aria-label="label(name) + ' · 节点内编辑'"
      :disabled="readonly"
      :value="value"
      :title="display(value)"
      @focus="focus"
      @change="commitField(node, name, $event)"
    >
      <option
        v-for="item in field.choices"
        :key="String(item)"
        :value="item"
        :disabled="blocked?.has(String(item))"
      >
        {{ display(item) }}
      </option>
    </select>
    <input
      v-else
      :aria-label="label(name) + ' · 节点内编辑'"
      type="number"
      :class="{ 'size-input': isSize(name) }"
      step="any"
      :min="field.minimum ?? undefined"
      :max="field.maximum ?? undefined"
      :value="value"
      :disabled="readonly"
      @focus="focus"
      @keydown.enter="blur"
      @change="commitField(node, name, $event)"
    />
  </div>
</template>
<style scoped>
.inline-setting {
  display: flex;
  align-items: center;
  gap: 2px;
}
.inline-setting button {
  padding: 0;
  min-width: 0;
  flex: none;
  font-size: 12px;
}
.inline-setting :is(select, input) {
  font-size: 12.5px;
  padding: 2px;
  color: var(--fg);
  text-align: right;
  flex: 1;
  width: 0;
  background: transparent;
  border-color: transparent;
  font-weight: 550;
}
.inline-setting :is(select, input):focus {
  border-color: var(--border);
  background: var(--surface);
}
.inline-setting .size-hint {
  font-size: 11px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.inline-setting .size-input {
  min-width: 0;
  appearance: textfield;
  font-variant-numeric: tabular-nums;
}
.inline-setting .size-input::-webkit-inner-spin-button {
  appearance: none;
}
.inline-setting option {
  background: var(--surface);
}
</style>
