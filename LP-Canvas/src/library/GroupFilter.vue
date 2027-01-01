<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { tx } from '../i18n/core.ts'
import { Search } from '@lucide/vue'
import { useSearchList } from '../ui/useSearchList'
import { useChoiceFilter } from './choiceList'
import type { Entry } from './collections'
defineOptions({ inheritAttrs: false })
const props = defineProps<{ model: boolean; entries: Entry[]; selected: number }>()
const query = defineModel<string>({ default: '' })
const { choices } = useChoiceFilter(() => props.entries, query)
const hiddenSelection = computed(() =>
  choices.value.some((r) => r.i === props.selected)
    ? ''
    : props.entries[props.selected]?.name || tx('未命名'),
)
const group = ref<HTMLElement>()
const searchable = computed(() => props.entries.length > 6 || !!query.value)
const { navigate, reveal, resultsList } = useSearchList(
  query,
  () => [props.selected, choices.value],
  () => !!group.value?.contains(document.activeElement),
)
// The group can first appear when expanding a single entry. Its list also
// changes from vertical to horizontal when the form gets narrow.
watch(
  resultsList,
  (list, _old, cleanup) => {
    if (!list) return
    const observer = new ResizeObserver(reveal)
    observer.observe(list)
    cleanup(() => observer.disconnect())
  },
  { flush: 'post' },
)
</script>
<template>
  <div ref="group" class="group-scope" :data-find-scope="searchable ? '' : undefined" @keydown="navigate">
    <div v-if="searchable" class="group-filter">
      <label class="search-field">
        <Search :size="15" />
        <input
          ref="searchField"
          v-model="query"
          type="search"
          aria-keyshortcuts="Control+f Meta+f"
          maxlength="120"
          :aria-label="model ? tx('筛选路径组') : tx('筛选组内数据集')"
          :placeholder="tx('筛选名称或路径')"
        />
        <small v-if="query" role="status">{{ choices.length }} / {{ entries.length }}</small>
      </label>
      <p v-if="query && hiddenSelection" role="status">{{ tx('当前选择仍为「{0}」', hiddenSelection) }}</p>
    </div>
    <div ref="resultsList" role="group" v-bind="$attrs">
      <slot :choices="choices" />
    </div>
  </div>
</template>
<style scoped>
.group-scope {
  display: contents;
}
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
