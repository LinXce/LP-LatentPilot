<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { Zap } from '@lucide/vue'
import { specs } from '../client'
import { changePolicy, policies, policyHints, policyOf, type Policy } from '../flow/acceleration'
import { current, doc, patch, readonly, select } from '../flow/editor'
import type { Block } from '../flow/types'
import ParamSelect from './ParamSelect.vue'

const props = defineProps<{ node: Block; compact?: boolean }>()
const policy = computed(() => policyOf(props.node))
function choose(e: Event) {
  if (readonly.value) return
  const value = (e.target as HTMLSelectElement).value as Policy
  if (!specs.value.runtime?.strategies?.includes(value)) return
  patch(props.node.id, changePolicy(doc.value, props.node, value))
}
function focus() {
  if (props.compact && current.value?.id !== props.node.id) select(props.node.id)
}
</script>
<template>
  <div
    v-if="specs.runtime?.strategies"
    class="strategy-picker nodrag"
    :class="{ miniature: compact }"
    @dblclick.stop
    @contextmenu.stop
  >
    <label :class="compact ? 'prop inline-setting' : 'strategy-setting'" :title="policyHints[policy]">
      <span>
        <Zap :size="compact ? 13 : 15" aria-hidden="true" />
        {{ tx('加速策略') }}
      </span>
      <ParamSelect
        :aria-label="compact ? tx('加速策略 · 节点内编辑') : tx('加速策略')"
        :value="policy"
        :disabled="readonly"
        @focus="focus"
        @change="choose"
      >
        <option v-for="mode in specs.runtime.strategies" :key="mode" :value="mode">
          {{ policies[mode] }}
        </option>
      </ParamSelect>
    </label>
    <p v-if="!compact" class="tip">{{ policyHints[policy] }}</p>
  </div>
</template>
<style scoped>
.strategy-picker {
  min-width: 0;
}
.strategy-picker label,
.strategy-picker span {
  display: flex;
  align-items: center;
  gap: 5px;
  white-space: nowrap;
}
.strategy-picker label {
  justify-content: space-between;
  cursor: pointer;
}
.strategy-picker span {
  flex-shrink: 0;
}
.strategy-picker svg {
  color: var(--a);
}
.strategy-picker select {
  min-width: 0;
  max-width: 100%;
  font-weight: 550;
}
.strategy-setting {
  font-size: 13px;
  font-weight: 600;
}
.strategy-setting select {
  width: max(52%, 9em);
  padding-block: 6px;
}
.strategy-picker .tip {
  margin: 6px 0 10px;
  line-height: 1.55;
}
.miniature label {
  border: 1px solid var(--node-field-line);
  padding-inline: 6px 4px;
}
.miniature label:focus-within {
  border-color: var(--a);
  box-shadow: var(--focus-ring);
}
.miniature select {
  flex: 1;
  width: 0;
  height: 25px;
  padding: 1px 0;
  border: 0;
  color: var(--a);
  background: transparent;
  text-align: right;
  text-align-last: right;
  font-size: inherit;
}
.miniature select:is(:focus, :open) {
  background: transparent;
  box-shadow: none;
  outline: 0;
}
</style>
