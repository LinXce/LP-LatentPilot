<script setup lang="ts">
import { Search } from '@lucide/vue'
defineProps<{ model: boolean; count: number; total: number; hiddenSelection?: string }>()
const query = defineModel<string>({ required: true })
</script>
<template>
  <div v-if="total > 6 || query" class="group-filter">
    <label>
      <Search :size="15" />
      <input
        v-model="query"
        type="search"
        maxlength="120"
        :aria-label="model ? '筛选路径组' : '筛选组内数据集'"
        placeholder="筛选名称或路径"
        @keydown.esc="!$event.isComposing && query && ($event.preventDefault(), (query = ''))"
      />
      <small v-if="query" role="status">{{ count }} / {{ total }}</small>
    </label>
    <p v-if="query && hiddenSelection" role="status">当前选择仍为「{{ hiddenSelection }}」</p>
  </div>
</template>
<style scoped>
.group-filter {
  min-width: 0;
}
.group-filter label {
  display: flex;
  gap: 5px;
  align-items: center;
  background: var(--deep);
  color: var(--muted);
  padding-inline: 8px;
  border: 1px solid var(--line);
}
.group-filter label:focus-within {
  border-color: var(--a);
  box-shadow: inset 2px 0 var(--a);
}
.group-filter label input[type='search'] {
  flex: 1;
  min-width: 0;
  font-size: 13px;
  padding: 6px 2px;
  box-shadow: none;
  border: 0;
}
.group-filter small {
  font: 12px var(--mono);
  white-space: nowrap;
}
.group-filter p {
  margin: 5px 0;
  overflow-wrap: anywhere;
  font-size: 12px;
  color: var(--muted);
}
</style>
