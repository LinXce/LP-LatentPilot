<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { Search } from '@lucide/vue'
defineProps<{ model: boolean; count: number; total: number; hiddenSelection?: string }>()
const query = defineModel<string>({ required: true })
</script>
<template>
  <div v-if="total > 6 || query" class="group-filter">
    <label class="search-field">
      <Search :size="15" />
      <input
        v-model="query"
        type="search"
        maxlength="120"
        :aria-label="model ? tx('筛选路径组') : tx('筛选组内数据集')"
        :placeholder="tx('筛选名称或路径')"
        @keydown.esc="!$event.isComposing && query && ($event.preventDefault(), (query = ''))"
      />
      <small v-if="query" role="status">{{ count }} / {{ total }}</small>
    </label>
    <p v-if="query && hiddenSelection" role="status">{{ tx('当前选择仍为「{0}」', hiddenSelection) }}</p>
  </div>
</template>
<style scoped>
.group-filter {
  min-width: 0;
}
.group-filter small {
  font-size: 12px;
  white-space: nowrap;
}
.group-filter p {
  margin: 5px 0;
  overflow-wrap: anywhere;
  font-size: 12px;
  color: var(--muted);
}
</style>
