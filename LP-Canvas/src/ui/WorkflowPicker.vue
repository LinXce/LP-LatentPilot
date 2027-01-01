<script setup lang="ts">
import { computed, onScopeDispose, ref, watch } from 'vue'
import { FolderOpen, History, Search, Workflow } from '@lucide/vue'
import { notify } from '../client'
import { openPage } from '../flow/editor'
import { searchKey } from '../flow/nodeSearch'
import { getRecent, recent } from '../flow/storage'
import { loadDraftFile, useDraftFiles } from '../flow/draftFiles'
import TemplateChoices from './TemplateChoices.vue'
import { useTemplateFilter } from './templateFilter'
import MenuTabs from './MenuTabs.vue'
import LocalWorkflows from './LocalWorkflows.vue'

const emit = defineEmits<{ opened: [] }>()
const sources = [
  { id: 'templates', label: '工作流模板', icon: Workflow },
  { id: 'local', label: '本地工作流', icon: FolderOpen },
  { id: 'recent', label: '最近草稿', icon: History },
] as const
const source = ref<(typeof sources)[number]['id']>('templates')
const { query, hint, filtered, reset, catalog, variant, expanded } = useTemplateFilter()
const searchLabel = computed(() => (source.value === 'templates' ? '筛选模板' : '筛选最近草稿'))
const drafts = useDraftFiles(
  computed(() => source.value === 'recent'),
  recent,
)
let request: AbortController | undefined
onScopeDispose(() => request?.abort())
watch(source, () => {
  request?.abort()
  reset()
})
const when = new Intl.DateTimeFormat('zh-CN', {
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
})
const entries = computed(() => {
  if (source.value === 'templates') return []
  const filter = searchKey(query.value)
  return drafts.value.filter((item) => !filter || searchKey(item.name).includes(filter))
})
async function open(index: number, e?: KeyboardEvent) {
  if (e?.isComposing || (e && !searchKey(query.value))) return
  e?.preventDefault()
  request?.abort()
  const controller = (request = new AbortController())
  try {
    const item = entries.value[index]
    const next =
      source.value === 'templates'
        ? filtered.value[index]?.create()
        : item?.key.startsWith('file:')
          ? await loadDraftFile(item.key, controller.signal)
          : item && getRecent(item.key)
    if (!next || controller.signal.aborted) return
    openPage(next)
    emit('opened')
  } catch (e) {
    if (!controller.signal.aborted) notify(e)
  }
}
</script>
<template>
  <div class="workflow-picker">
    <MenuTabs id="workflow" v-model="source" label="工作流来源" :items="sources" />
    <div role="tabpanel" id="workflow-panel" :aria-labelledby="'workflow-' + source">
      <LocalWorkflows v-if="source === 'local'" quick @opened="emit('opened')" />
      <template v-else>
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
        <p v-if="source === 'templates' && hint" class="template-hint">{{ hint }}</p>
        <div :key="source + query" class="workflow-list" :class="source">
          <template v-if="source === 'templates'">
            <TemplateChoices
              v-if="filtered.length"
              :catalog="catalog"
              :searching="!!query.trim()"
              wide
              @choose="open"
              @variant="variant = $event"
              @toggle="expanded = !expanded"
            />
            <p v-else>
              没有匹配的工作流
              <button type="button" @click="reset">清空筛选</button>
            </p>
          </template>
          <template v-else>
            <button v-for="(item, i) in entries" :key="item.key" @click="open(i)" :title="item.name">
              <span>{{ item.name }}</span>
              <time>{{ when.format(item.updated) }}</time>
            </button>
            <p v-if="!entries.length">{{ query.trim() ? '没有匹配的草稿' : '暂无最近草稿' }}</p>
          </template>
        </div>
      </template>
    </div>
  </div>
</template>
<style scoped>
.workflow-picker {
  min-width: 0;
  padding: 7px 12px 12px;
}
.workflow-picker :deep(.menu-tabs button) {
  flex: 1;
  padding-inline: 4px;
  white-space: nowrap;
}
@media (max-width: 780px) {
  .workflow-picker :deep(.menu-tabs button) {
    font-size: 12px;
    padding-inline: 1px;
  }
  .workflow-picker :deep(.menu-tabs svg) {
    display: none;
  }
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
.workflow-list > button {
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
  grid-column: 1 / -1;
  padding-left: 8px;
  color: var(--muted);
}
.workflow-list.templates {
  max-height: min(400px, 100dvh - 232px);
}
@media (max-width: 600px), (max-height: 470px) {
  .workflow-list,
  .workflow-list.templates {
    max-height: none;
    overflow: visible;
  }
}
</style>
