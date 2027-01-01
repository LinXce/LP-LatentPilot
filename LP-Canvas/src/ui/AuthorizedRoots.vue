<script setup lang="ts">
import { tx, uiLocale } from '../i18n/core.ts'
import { computed, ref, watch } from 'vue'
import { Search } from '@lucide/vue'
import { roles } from '../flow/resources'
import type { Place } from '../flow/types'

const props = defineProps<{ items: Place[]; settings?: boolean }>()
const query = ref('')
const order = ref<'original' | 'asc' | 'desc'>('original')
const missingOnly = ref(false)
const missing = computed(() => props.items.filter((row) => !row.available).length)
const normalize = (value: string) => value.normalize('NFKC').toLowerCase().replaceAll('\\', '/')
const byName = computed(
  () =>
    new Intl.Collator(uiLocale() === 'zh-CN' ? 'zh-Hans-CN-u-co-pinyin' : 'en-US', {
      numeric: true,
      sensitivity: 'base',
    }),
)
const showTools = computed(() => props.items.length > 8 || !!query.value || order.value !== 'original')
const rows = computed(() => {
  const words = normalize(query.value).split(/\s+/).filter(Boolean)
  const result = props.items.filter((item) => {
    if (props.settings && missing.value && missingOnly.value && item.available) return false
    if (!words.length) return true
    const text = normalize(roles[item.role] + '\n' + item.path)
    return words.every((word) => text.includes(word))
  })
  if (order.value !== 'original') {
    const sign = order.value === 'asc' ? 1 : -1
    const { compare } = byName.value
    result.sort((a, b) => sign * (compare(a.name, b.name) || compare(a.path, b.path)))
  }
  return result
})
const list = ref<HTMLElement>()
watch(
  [query, order, missingOnly],
  () => {
    if (list.value) list.value.scrollTop = 0
  },
  { flush: 'post' },
)
watch(missing, (count) => {
  if (!count) missingOnly.value = false
})
</script>
<template>
  <div v-if="showTools" class="root-tools">
    <label class="search-field">
      <Search :size="15" aria-hidden="true" />
      <input
        type="search"
        v-model="query"
        maxlength="260"
        :aria-label="tx('搜索授权目录')"
        :placeholder="settings ? tx('搜索目录用途或路径') : tx('搜索授权目录')"
        @keydown.esc="!$event.isComposing && query && ($event.preventDefault(), (query = ''))"
      />
      <small role="status">{{ rows.length }} / {{ items.length }}</small>
    </label>
    <select v-model="order" :aria-label="tx('授权目录排序')">
      <option value="original">{{ tx('登记顺序') }}</option>
      <option value="asc">{{ tx('首字母 A → Z') }}</option>
      <option value="desc">{{ tx('首字母 Z → A') }}</option>
    </select>
    <button
      v-if="settings && missing"
      class="outline"
      :aria-pressed="missingOnly"
      @click="missingOnly = !missingOnly"
      :aria-label="tx('只看失效目录')"
    >
      {{ tx('只看失效 · {0}', missing) }}
    </button>
  </div>
  <div ref="list" :class="{ 'root-results': showTools }">
    <template v-for="row in rows" :key="row.id"><slot :item="row" /></template>
    <p v-if="!rows.length && items.length">{{ tx('没有匹配的授权目录。') }}</p>
  </div>
</template>
<style scoped>
.root-tools {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin: 4px 0 8px;
}
.root-tools label {
  flex: 1 1 185px;
}
.root-tools small {
  white-space: nowrap;
  font-size: 12px;
  color: var(--muted);
}
.root-tools select,
.root-tools button {
  width: auto;
  font-size: 13px;
  padding: 6px 8px;
}
.root-tools button[aria-pressed='true'] {
  color: var(--a);
  border-color: var(--accent-line);
  background: var(--active);
}
.root-results {
  max-height: min(36dvh, 340px);
  overflow: auto;
  scrollbar-gutter: stable;
}
</style>
