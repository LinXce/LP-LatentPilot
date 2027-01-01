<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onScopeDispose, ref, shallowRef, watch } from 'vue'
import { FolderOpen, History, RefreshCw } from '@lucide/vue'
import { connecting, online, reconnect } from '../client'
import { readonly, openPage } from '../flow/editor'
import { readWorkflow } from '../flow/graph'
import { getRecent, recent } from '../flow/storage'
import { loadDraftFile, useDraftFiles } from '../flow/draftFiles'
import type { Workflow } from '../flow/types'
import { searchKey } from '../flow/nodeSearch'
import { available, dateLabel, message, opened, pageBusy, useRecords, type Kind } from '../library/state'
import { useActions } from '../library/actions'
import EntryForm from '../library/EntryForm.vue'
import ShelfIndex from '../library/ShelfIndex.vue'
import WorkflowPreview from '../library/WorkflowPreview.vue'

const props = defineProps<{ quick?: boolean }>()
const emit = defineEmits<{ opened: [] }>()
const kind = ref<Kind>('workflow')
const {
  query,
  list,
  active,
  selected,
  offset,
  limit,
  total,
  loading,
  error,
  order,
  sortBy,
  select,
  load,
  reload,
} = useRecords(kind, !props.quick)
const { apply, pending, create, form } = useActions(kind, ref(), error)
const history = ref(false)
const drafts = computed(() => !props.quick && (history.value || !available.value))
function refreshOnReturn() {
  if (
    available.value &&
    !drafts.value &&
    !pending.value &&
    !form.value &&
    !loading.value &&
    !document.hidden
  )
    void load(offset.value, active.value)
}
window.addEventListener('focus', refreshOnReturn)
onScopeDispose(() => window.removeEventListener('focus', refreshOnReturn))
const draftQuery = ref('')
const draftKey = ref('')
const draftError = ref('')
const historyEntries = useDraftFiles(drafts, recent)
const recovery = shallowRef<Workflow>()
let openAfterLoad = ''
const matches = computed(() => {
  const filter = searchKey(draftQuery.value)
  return historyEntries.value.filter((item) => !filter || searchKey(item.name).includes(filter))
})
const current = computed(
  () => matches.value.find((item) => item.key === draftKey.value) ?? matches.value[0],
)
watch(
  current,
  async (item, _, cleanup) => {
    draftError.value = ''
    recovery.value = undefined
    openAfterLoad = ''
    if (!item?.key.startsWith('file:')) return
    const controller = new AbortController()
    cleanup(() => controller.abort())
    try {
      const flow = await loadDraftFile(item.key, controller.signal)
      if (!controller.signal.aborted) {
        recovery.value = flow
        if (openAfterLoad === item.key) open()
      }
    } catch (e) {
      if (!controller.signal.aborted) draftError.value = message(e)
    }
  },
  { flush: 'sync' },
)
const preview = computed(() => {
  try {
    if (drafts.value && current.value?.key.startsWith('file:')) return recovery.value
    if (drafts.value) return current.value && getRecent(current.value.key)
    return selected.value && readWorkflow(JSON.stringify(selected.value.payload))
  } catch {
    return undefined
  }
})
const canOpen = computed(
  () =>
    !!preview.value &&
    !pending.value &&
    !readonly.value &&
    !pageBusy.value &&
    (drafts.value || (!loading.value && !error.value)),
)
async function openSaved(id: string) {
  if (!available.value || pageBusy.value || pending.value || (!active.value && loading.value)) return
  const row = selected.value?.id === id ? selected.value : list.value.find((item) => item.id === id)
  if (row && (await apply(row, false))) emit('opened')
}
function choose(id: string) {
  if (props.quick) void openSaved(id)
  else if (id !== active.value) void select(id, true)
}
function openDraft(key: string) {
  draftKey.value = key
  if (key.startsWith('file:') && !recovery.value) {
    openAfterLoad = key
    return
  }
  open()
}
function open() {
  if (!canOpen.value) return
  if (!drafts.value) return openSaved(active.value)
  try {
    openPage(preview.value!)
    opened.value = undefined
    emit('opened')
  } catch (e) {
    draftError.value = message(e)
  }
}
async function saved(id: string) {
  form.value = undefined
  history.value = false
  await reload(id)
}
defineExpose({ canOpen, open, saveCurrent: () => create(), pending })
</script>
<template>
  <div class="local-workflows" :class="{ quick }" :aria-busy="pending" :inert="pending">
    <div class="local-index">
      <div v-if="!quick" class="locations" role="group" :aria-label="tx('本地工作流来源')">
        <button :aria-pressed="!drafts" :disabled="!available" @click="history = false">
          <FolderOpen :size="15" />
          {{ tx('已保存') }}
        </button>
        <button :aria-pressed="drafts" @click="history = true">
          <History :size="15" />
          {{ tx('最近草稿') }}
        </button>
      </div>
      <template v-if="drafts">
        <input
          type="search"
          v-model="draftQuery"
          :placeholder="tx('搜索最近草稿')"
          :aria-label="tx('搜索最近草稿')"
          @keydown.enter="!$event.isComposing && draftQuery.trim() && open()"
        />
        <div class="draft-list scroll" :aria-label="tx('最近草稿列表')">
          <button
            v-for="item in matches"
            :key="item.key"
            :aria-current="item.key === current?.key"
            @click="draftKey = item.key"
            @dblclick="openDraft(item.key)"
            @keydown.enter.prevent="openDraft(item.key)"
          >
            <strong>{{ item.name }}</strong>
            <time>{{ dateLabel.format(item.updated) }}</time>
          </button>
          <p v-if="!matches.length">{{ draftQuery.trim() ? tx('没有匹配的草稿') : tx('暂无最近草稿') }}</p>
        </div>
      </template>
      <ShelfIndex
        v-else-if="available"
        v-model="query"
        kind="workflow"
        open-on-enter
        :focus-search="!quick"
        :order="order"
        :items="list"
        :active="active"
        :offset="offset"
        :total="total"
        :limit="limit"
        :loading="loading"
        @sort="sortBy"
        @select="choose"
        @activate="openSaved"
        @page="load"
        @refresh="load(offset, active, !quick)"
      />
      <div v-if="!available" class="status">
        {{ online ? tx('当前引擎未提供工作流库。') : tx('连接本机引擎后可查看已保存的工作流。') }}
        <button class="outline" :disabled="connecting" @click="reconnect">
          <RefreshCw :size="14" />
          {{ tx('重新连接') }}
        </button>
      </div>
      <p v-if="quick && error" role="alert" class="error">{{ error }}</p>
    </div>
    <section v-if="!quick" class="local-preview" :aria-label="tx('工作流预览')">
      <p v-if="drafts ? draftError : error" class="error" role="alert">{{ drafts ? draftError : error }}</p>
      <p v-else-if="drafts ? current?.key.startsWith('file:') && !recovery : loading" role="status">
        {{ tx('正在读取工作流…') }}
      </p>
      <template v-else-if="preview">
        <h3>{{ preview.name }}</h3>
        <small v-if="drafts">{{ tx('最近草稿 · {0}', dateLabel.format(current.updated)) }}</small>
        <small v-else-if="selected">{{ tx('本机已保存 · {0}', dateLabel.format(selected.updated)) }}</small>
        <small v-if="!drafts && selected?.info.file" class="file-name" :title="String(selected.info.file)">
          {{ selected.info.file }}
        </small>
        <WorkflowPreview :graph="preview" show-parts :label="tx('待打开工作流的节点与连线')" />
      </template>
      <p v-else-if="drafts ? current : selected" role="alert" class="error">
        {{ tx('无法读取此工作流，请重新选择。当前画布已保留。') }}
      </p>
      <div v-else class="notice">
        <FolderOpen :size="32" />
        <template v-if="drafts">{{ tx('切换工作流后，可以在这里找回上一份草稿。') }}</template>
        <template v-else-if="query.trim()">{{ tx('换个名称或拼音首字母试试。') }}</template>
        <template v-else>
          <strong>{{ tx('保存或导入工作流') }}</strong>
          {{ tx('点下方「保存当前画布」，或在「导入工作流」中选择本地文件。') }}
        </template>
      </div>
    </section>
  </div>
  <EntryForm v-if="form" :initial="form" @close="form = undefined" @saved="saved($event.id)" />
</template>
<style scoped>
.local-workflows {
  display: grid;
  grid-template-columns: minmax(262px, 0.95fr) minmax(0, 1.5fr);
  gap: 24px;
  min-height: min(430px, 50dvh);
}
.local-index {
  display: flex;
  overflow: clip;
  border-radius: var(--radius-menu);
  flex-direction: column;
  min-width: 0;
  height: clamp(280px, 51dvh, 462px);
  border: 1px solid var(--line);
}
.local-index :deep(.shelf-index) {
  border: 0;
  flex: 1;
}
.locations {
  display: flex;
  gap: 4px;
  padding: 4px;
  background: var(--raised);
  border-bottom: 1px solid var(--line);
}
.locations button {
  flex: 1;
  font-size: 13px;
  min-height: 32px;
  gap: 6px;
}
.locations [aria-pressed='true'] {
  background: var(--surface);
  color: var(--a);
  box-shadow: 0 1px 3px var(--shadow);
  font-weight: 600;
}
.local-index > input {
  margin: 12px 10px 6px;
  font-size: 13px;
}
.draft-list {
  flex: 1;
  padding: 3px 10px;
  min-height: 0;
}
.draft-list button {
  display: grid;
  width: 100%;
  justify-content: stretch;
  gap: 4px;
  text-align: left;
  padding: 8px 12px;
}
.draft-list [aria-current='true'] {
  color: var(--a);
  background: var(--active);
}
.draft-list strong {
  text-overflow: ellipsis;
  overflow: hidden;
  white-space: nowrap;
}
.draft-list time,
small,
.status {
  font-size: 12px;
  color: var(--muted);
}
.local-preview {
  min-width: 0;
  overflow-wrap: anywhere;
}
@media (min-width: 681px) {
  .local-workflows:not(.quick) {
    height: clamp(282px, 88dvh - 204px, 486px);
    min-height: 0;
    grid-template-rows: minmax(0, 1fr);
  }
  .local-workflows:not(.quick) .local-index {
    height: 100%;
    min-height: 0;
  }
  .local-preview {
    overflow: auto;
    overscroll-behavior: contain;
  }
}
.file-name {
  display: block;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  margin-top: 4px;
}
h3 {
  margin: 4px 0;
  font-size: 17px;
}
.local-preview :deep(.flow-preview) {
  margin-top: 16px;
}
.local-preview :deep(.record-fields) {
  display: grid;
  grid-template-columns: 80px minmax(0, 1fr);
  gap: 6px;
  font-size: 13px;
}
.local-preview :deep(dt) {
  color: var(--muted);
}
.local-preview :deep(dd) {
  margin: 0;
}
.notice {
  display: grid;
  height: 100%;
  place-content: center;
  justify-items: center;
  gap: 12px;
  color: var(--muted);
  text-align: center;
  padding: 20px;
}
.status {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 12px;
}
.quick {
  display: block;
  min-height: 0;
}
.quick .local-index {
  height: auto;
  max-height: min(445px, 100dvh - 167px);
  border: 0;
}
.quick .error {
  margin: 8px;
  font-size: 12px;
  overflow-wrap: anywhere;
}
@media (max-width: 680px), (max-height: 480px) {
  .local-index :deep(.shelf-list) {
    display: block;
    max-height: 145px;
    overflow-y: auto;
    overflow-x: hidden;
  }
  .local-index :deep(.shelf-list button) {
    width: 100%;
    min-height: 38px;
    border-color: transparent;
    padding: 5px 7px;
  }
  .local-index :deep(.shelf-list button[aria-current='true']) {
    border-left-color: var(--a);
  }
  .local-index :deep(.shelf-list span) {
    display: flex;
    flex: 1;
    justify-content: space-between;
    align-items: center;
    gap: 5px;
  }
  .local-index :deep(.shelf-list strong) {
    font-size: 13px;
  }
  .local-index :deep(.shelf-list small) {
    display: none;
  }
  .quick .local-index {
    max-height: none;
  }
}
@media (max-width: 680px) {
  .local-workflows {
    grid-template-columns: minmax(0, 1fr);
    gap: 10px;
    min-height: 0;
  }
  .local-index {
    height: auto;
  }
  .draft-list {
    max-height: 152px;
  }
  .local-preview :deep(.flow-preview) {
    max-height: 118px;
    margin-top: 8px;
  }
  .notice {
    padding: 12px;
  }
}
</style>
