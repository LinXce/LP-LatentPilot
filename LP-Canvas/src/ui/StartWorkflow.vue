<script setup lang="ts">
import { computed, ref, watch, nextTick } from 'vue'
import { FilePlus2, Search, ArrowRight, Workflow, FolderOpen, FileInput, Save } from '@lucide/vue'
import { blank } from '../flow/graph'
import type { MossVariant } from '../flow/trainingTemplates'
import { useTemplateFilter } from './templateFilter'
import TemplateChoices from './TemplateChoices.vue'
import { activePage, doc, readonly, openPage } from '../flow/editor'
import { available, opened, pageBusy } from '../library/state'
import { startOpen, prepareOpen, type WorkflowSource } from './setup'
import WorkflowPreview from '../library/WorkflowPreview.vue'
import Modal from './Modal.vue'
import MenuTabs from './MenuTabs.vue'
import LocalWorkflows from './LocalWorkflows.vue'
import ImportWorkflow from './ImportWorkflow.vue'

const emit = defineEmits<{ opened: [] }>()
function openedLocal() {
  close()
  emit('opened')
}
const sources = [
  { id: 'templates', label: '工作流模板', icon: Workflow },
  { id: 'local', label: '本地工作流', icon: FolderOpen },
  { id: 'import', label: '导入工作流', icon: FileInput },
] as const
const source = ref<WorkflowSource>(startOpen.value ?? 'templates')
const local = ref<InstanceType<typeof LocalWorkflows>>()
function close() {
  startOpen.value = undefined
}

const empty = {
  group: '',
  title: '空白画布',
  summary: '从零搭建工作流。可以从节点库拖入节点，或双击画布搜索。',
  create: blank,
}
const { query, hint, filtered, reset, catalog, variant, expanded } = useTemplateFilter(empty)
const name = ref('')
const list = ref<HTMLDivElement>()
const selected = ref('')
const choice = computed(
  () =>
    filtered.value.find((t) => t.title === selected.value) ??
    filtered.value.find((t) => t !== empty) ??
    filtered.value[0],
)
// Generate a private preview only for the selected template, never for the whole list.
const graph = computed(() => choice.value?.create())
function switchVersion(version: MossVariant) {
  const purpose = choice.value?.start?.purpose
  variant.value = version
  const options = filtered.value.filter((t) => t.start?.variant === version)
  selected.value = (options.find((t) => t.start?.purpose === purpose) ?? options[0])?.title ?? ''
}
watch(
  query,
  () => {
    selected.value = ''
    list.value?.scrollTo(0, 0)
  },
  { flush: 'sync' },
)
async function move(e: KeyboardEvent) {
  if (e.isComposing || !choice.value || !['ArrowUp', 'ArrowDown'].includes(e.key)) return
  e.preventDefault()
  const options = filtered.value
  const next = options.indexOf(choice.value) + (e.key === 'ArrowUp' ? -1 : 1)
  selected.value = options[(next + options.length) % options.length].title
  await nextTick()
  const button = list.value?.querySelector<HTMLButtonElement>('[aria-pressed=true]')
  if (!(e.target instanceof HTMLInputElement)) button?.focus({ preventScroll: true })
  button?.scrollIntoView({ block: 'nearest' })
}
function create() {
  const w = graph.value
  if (!w || readonly.value || pageBusy.value || !startOpen.value) return
  const next = { ...w, name: name.value.trim() || w.name }
  opened.value = undefined
  openPage(next)
  close()
  if (w.nodes.length) prepareOpen.value = true
}
</script>
<template>
  <Modal
    title="选择工作流"
    :data-unsaved="name.trim() ? true : undefined"
    class="new-workflow"
    :class="{ 'browsing-local': source === 'local' }"
    @close="close"
  >
    <MenuTabs id="start" v-model="source" label="选择工作流来源" :items="sources" />
    <div id="start-panel" role="tabpanel" :aria-labelledby="'start-' + source">
      <LocalWorkflows v-if="source === 'local'" ref="local" @opened="openedLocal" />
      <ImportWorkflow v-else-if="source === 'import'" />
      <div v-else class="start-grid">
        <div class="catalog" @keydown="move">
          <label class="search">
            <Search :size="15" />
            <input
              type="search"
              v-model="query"
              aria-label="搜索工作流模板"
              placeholder="搜索底模或训练用途"
              autofocus
            />
          </label>
          <p v-if="hint" class="template-hint">{{ hint }}</p>
          <div class="choices scroll" ref="list" role="group" aria-label="选择起点">
            <TemplateChoices
              v-if="choice"
              :catalog="catalog"
              :searching="!!query.trim()"
              :selection="choice.title"
              @choose="selected = filtered[$event].title"
              @variant="switchVersion"
              @toggle="expanded = !expanded"
            />
            <p v-else>
              没有找到模板。
              <button type="button" @click="reset">清空筛选</button>
            </p>
          </div>
        </div>
        <div class="example" v-if="choice && graph">
          <div class="intro" aria-live="polite">
            <h3>{{ choice.title }}</h3>
            <p>{{ choice.summary }}</p>
          </div>
          <WorkflowPreview
            v-if="graph.nodes.length"
            :graph="graph"
            :key="choice.title"
            show-parts
            label="所选模板的节点与连线"
          />
          <div v-else class="empty">
            <FilePlus2 :size="38" />
            自主编排节点
          </div>
          <label class="name">
            工作流名称
            <input v-model="name" :placeholder="graph.name" aria-label="新工作流名称" />
          </label>
          <small>工作流名称用于区分草稿。权重名称在「权重输出」中设置。</small>
        </div>
      </div>
    </div>
    <template #footer>
      <button
        v-if="source === 'local' && available"
        class="save-local"
        @click="local?.saveCurrent()"
        :disabled="local?.pending || pageBusy"
        :title="'将「' + doc.name + '」另存为本地工作流'"
      >
        <Save :size="15" />
        {{ activePage.binding ? '另存为副本' : '保存当前画布' }}
      </button>
      <span class="previous" :title="doc.name">在新页签中打开，保留「{{ doc.name }}」</span>
      <button class="outline" @click="close">取消</button>
      <button v-if="source === 'local'" class="primary" :disabled="!local?.canOpen" @click="local?.open()">
        <FolderOpen :size="16" />
        打开工作流
      </button>
      <button
        v-else-if="source === 'templates'"
        class="primary"
        :disabled="!graph || pageBusy || readonly"
        @click="create"
      >
        {{ graph?.nodes.length ? '创建并配置' : '创建空白画布' }}
        <ArrowRight :size="16" />
      </button>
    </template>
  </Modal>
</template>
<style scoped>
.modal.new-workflow {
  width: min(94vw, 830px);
}
/* Keep the list under the pointer while the first click replaces the preview. */
.modal.new-workflow.browsing-local {
  height: min(88dvh, 690px);
}
.browsing-local :deep(.modal-content) {
  flex: 1;
  overflow-anchor: none;
}
.new-workflow :deep(.modal-content) {
  padding-top: 6px;
}
.new-workflow :deep(.menu-tabs) {
  margin-bottom: 15px;
}
@media (max-width: 500px) {
  .new-workflow :deep(.menu-tabs button) {
    padding-inline: 3px;
    font-size: 12px;
    white-space: nowrap;
  }
  .new-workflow :deep(.menu-tabs svg) {
    display: none;
  }
}
.save-local {
  margin-right: auto;
  font-size: 13px;
  color: var(--a);
  gap: 6px;
}
.save-local + .previous {
  text-align: center;
}
@media (max-width: 420px) {
  .new-workflow :deep(footer button) {
    padding-inline: 6px;
    font-size: 12px;
  }
  .save-local svg {
    display: none;
  }
}
.start-grid {
  display: grid;
  grid-template-columns: minmax(218px, 0.87fr) minmax(0, 1.5fr);
  gap: 24px;
  min-height: min(430px, 50dvh);
}
.catalog {
  min-width: 0;
  display: flex;
  flex-direction: column;
}
.search {
  display: flex;
  align-items: center;
  border: 1px solid var(--line);
  padding-inline-start: 9px;
  gap: 4px;
  background: var(--deep);
  color: var(--muted);
}
.search input {
  width: 100%;
  min-width: 0;
  border: 0;
  box-shadow: none;
}
.search:focus-within {
  border-color: var(--a);
}
.choices {
  max-height: clamp(210px, 88dvh - 214px, 448px);
  scrollbar-width: thin;
  margin-top: 8px;
  padding: 2px;
}
.example {
  display: flex;
  flex-direction: column;
  min-width: 0;
  gap: 10px;
}
h3 {
  font-size: 17px;
  margin: 2px 0 4px;
}
.intro p {
  margin: 0;
  min-height: 3.4em;
}
.empty {
  display: grid;
  place-content: center;
  justify-items: center;
  gap: 12px;
  min-height: 180px;
  background: var(--raised);
  color: var(--a);
}
.example :deep(.record-fields) {
  display: grid;
  grid-template-columns: 80px minmax(0, 1fr);
  font-size: 13px;
  gap: 6px;
  margin: 0;
}
.example :deep(dt),
small {
  color: var(--muted);
}
.example :deep(dd) {
  margin: 0;
}
.name {
  display: grid;
  gap: 7px;
  font-weight: 550;
  font-size: 13px;
  margin-top: auto;
}
.name input {
  font-weight: 400;
}
small,
.previous {
  font-size: 12px;
  color: var(--muted);
  line-height: 1.6;
}
.previous {
  min-width: 0;
  flex: 1;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
@media (max-width: 680px) {
  .start-grid {
    grid-template-columns: minmax(0, 1fr);
    gap: 12px;
  }
  .choices {
    max-height: clamp(164px, 32dvh, 210px);
    border-bottom: 1px solid var(--line);
  }
  .intro p {
    min-height: 0;
  }
  .example :deep(.flow-preview) {
    max-height: 122px;
    object-fit: contain;
  }
  .previous {
    display: none;
  }
  .empty {
    min-height: 72px;
  }
  .new-workflow :deep(.modal-content) {
    padding: 14px;
  }
}
</style>
