<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { History, Search, Workflow } from '@lucide/vue'
import { notify, snapshot } from '../client'
import { replace } from '../flow/editor'
import { searchKey } from '../flow/nodeSearch'
import { getRecent, recent } from '../flow/storage'
import { availableTemplates } from '../flow/templates'
import MenuTabs from './MenuTabs.vue'

const emit = defineEmits<{ opened: [] }>()
const sources = [
  { id: 'templates', label: '工作流模板', icon: Workflow },
  { id: 'recent', label: '最近工作流', icon: History },
] as const
const source = ref<'templates' | 'recent'>('templates')
const query = ref('')
const searchLabel = computed(() => (source.value === 'templates' ? '筛选模板' : '筛选最近工作流'))
watch(source, () => (query.value = ''))
const when = new Intl.DateTimeFormat('zh-CN', {
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
})
const choices = computed(() =>
  source.value === 'templates'
    ? availableTemplates(snapshot.value.capabilities.features, snapshot.value.catalogs).map((t) => ({
        key: t.title,
        name: t.title,
        open: t.create,
        stamp: '',
      }))
    : recent.value.map((item) => ({
        key: item.key,
        name: item.name,
        open: () => getRecent(item.key),
        stamp: item.updated ? when.format(item.updated) : '',
      })),
)
const entries = computed(() => {
  const filter = searchKey(query.value)
  return filter ? choices.value.filter((item) => searchKey(item.name).includes(filter)) : choices.value
})
function open(index: number, e?: KeyboardEvent) {
  if (e?.isComposing || (e && !searchKey(query.value))) return
  e?.preventDefault()
  const item = entries.value[index]
  if (!item) return
  try {
    replace(item.open())
    emit('opened')
  } catch (e) {
    notify(e)
  }
}
</script>
<template>
  <div class="workflow-picker">
    <MenuTabs id="workflow" v-model="source" label="工作流来源" :items="sources" />
    <div role="tabpanel" id="workflow-panel" :aria-labelledby="'workflow-' + source">
      <label class="workflow-search">
        <Search :size="14" />
        <input
          type="search"
          :aria-label="searchLabel"
          :placeholder="searchLabel"
          v-model="query"
          @keydown.enter="open(0, $event)"
        />
      </label>
      <div :key="source + query" class="workflow-list" :class="source">
        <button v-for="(item, i) in entries" :key="item.key" @click="open(i)" :title="item.name">
          <span>{{ item.name }}</span>
          <time v-if="item.stamp">{{ item.stamp }}</time>
        </button>
        <p v-if="!entries.length">{{ query.trim() ? '没有匹配的工作流' : '暂无最近工作流' }}</p>
      </div>
    </div>
  </div>
</template>
<style scoped>
.workflow-picker {
  min-width: 0;
  padding: 7px 12px 12px;
}
.workflow-search {
  display: flex;
  align-items: center;
  margin: 12px 3px 6px;
  padding-left: 8px;
  border: 1px solid var(--line);
  background: var(--deep);
  color: var(--muted);
}
.workflow-search:focus-within {
  border-color: var(--a);
  box-shadow: inset 2px 0 var(--a);
}
.workflow-search input {
  border: 0;
  box-shadow: none;
  width: 100%;
  padding-block: 6px;
}
.workflow-list {
  max-height: min(432px, 100dvh - 194px);
  overflow: auto;
  padding: 3px;
  overscroll-behavior: contain;
}
.workflow-list button {
  display: flex;
  text-align: left;
  justify-content: space-between;
  padding: 7px 8px;
  width: 100%;
}
.workflow-list span {
  overflow: hidden;
  text-overflow: ellipsis;
}
.workflow-list time {
  color: var(--muted);
  font-size: 11px;
}
.workflow-list p {
  padding-left: 8px;
  color: var(--muted);
}
@media (min-width: 960px) {
  .workflow-list.templates {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    column-gap: 12px;
  }
  .workflow-list button {
    min-width: 0;
  }
}
@media (max-width: 600px), (max-height: 470px) {
  .workflow-list {
    max-height: none;
    overflow: visible;
  }
}
</style>
