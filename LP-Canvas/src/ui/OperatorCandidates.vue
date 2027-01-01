<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { ChevronDown } from '@lucide/vue'
import { operatorNames, operatorReason } from '../run/operatorEvents'

const props = defineProps<{ states: Record<string, string> }>()
const options = computed(() =>
  Object.entries(props.states)
    .filter(([, value]) => typeof value === 'string')
    .sort((a, b) => Number(b[1] === 'candidate') - Number(a[1] === 'candidate')),
)
const count = computed(() => options.value.filter(([, state]) => state === 'candidate').length)
</script>
<template>
  <details v-if="options.length" class="operator-candidates">
    <summary>
      <ChevronDown :size="14" aria-hidden="true" />
      <strong>{{ tx('候选算子') }}</strong>
      <span>{{ tx('{0} / {1} 项可尝试', count, options.length) }}</span>
    </summary>
    <p>{{ tx('按当前设置筛选，实际调用和回退见训练日志的「算子实测」。') }}</p>
    <ul>
      <li
        v-for="[key, state] of options"
        :key="key"
        :class="{ eligible: state === 'candidate' }"
        :data-operator="key"
      >
        <span>{{ operatorNames[key] ?? key }}</span>
        <span>{{ state === 'candidate' ? tx('可尝试') : operatorReason(state) }}</span>
      </li>
    </ul>
  </details>
</template>
<style scoped>
.operator-candidates {
  min-width: 0;
  font-size: 12px;
  line-height: 1.55;
  margin-block: 5px;
}
.operator-candidates > summary {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 6px 0;
  list-style: none;
  cursor: pointer;
  color: var(--a);
}
.operator-candidates > summary span {
  margin-left: auto;
  color: var(--muted);
  text-align: right;
}
.operator-candidates:not([open]) > summary svg {
  transform: rotate(-90deg);
}
.operator-candidates p {
  margin: 2px 0 6px;
  color: var(--muted);
}
.operator-candidates ul {
  list-style: none;
  padding: 0;
  margin: 0;
}
.operator-candidates li {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 10px;
  padding-block: 5px;
  border-top: 1px solid var(--line);
  color: var(--fg);
  overflow-wrap: anywhere;
}
.operator-candidates li span:last-child {
  color: var(--muted);
  text-align: right;
}
.operator-candidates li.eligible span:last-child {
  color: var(--a);
  font-weight: 600;
}
</style>
