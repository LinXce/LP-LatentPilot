<script setup lang="ts">
import { computed, ref, watch, nextTick } from 'vue'
import { Check, FilePlus2, Search, ArrowRight } from '@lucide/vue'
import { snapshot } from '../client'
import { blank } from '../flow/graph'
import { dataSearchTerm } from '../flow/dataNames'
import { searchKey } from '../flow/nodeSearch'
import { availableTemplates } from '../flow/templates'
import { doc, readonly, replace } from '../flow/editor'
import { opened, pageBusy } from '../library/state'
import { startOpen, prepareOpen } from './setup'
import WorkflowPreview from '../library/WorkflowPreview.vue'
import Modal from './Modal.vue'

const empty = {
  title: '空白画布',
  summary: '从零搭建工作流。可以从节点库拖入节点，或双击画布搜索。',
  create: blank,
}
const choices = computed(() => [
  empty,
  ...availableTemplates(snapshot.value.capabilities.features, snapshot.value.catalogs),
])
const query = ref('')
const name = ref('')
const list = ref<HTMLDivElement>()
const selected = ref('')
const filtered = computed(() => {
  const q = dataSearchTerm(searchKey(query.value))
  if (!q) return choices.value
  return choices.value.filter((t) => searchKey(t.title + ' ' + t.summary).includes(q))
})
const choice = computed(
  () =>
    filtered.value.find((t) => t.title === selected.value) ??
    filtered.value.find((t) => t !== empty) ??
    filtered.value[0],
)
// Generate a private preview only for the selected template, never for the whole list.
const graph = computed(() => choice.value?.create())
watch(query, () => {
  selected.value = ''
  list.value?.scrollTo(0, 0)
})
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
  replace(next)
  startOpen.value = false
  if (w.nodes.length) prepareOpen.value = true
}
</script>
<template>
  <Modal
    title="新建工作流"
    :data-unsaved="name.trim() ? true : undefined"
    class="new-workflow"
    @close="startOpen = false"
  >
    <div class="start-grid">
      <div class="catalog" @keydown="move">
        <label class="search">
          <Search :size="15" />
          <input
            type="search"
            v-model="query"
            aria-label="搜索工作流模板"
            placeholder="搜索底模、用途或模板"
            autofocus
          />
        </label>
        <div class="choices scroll" ref="list" role="group" aria-label="选择起点">
          <button
            type="button"
            v-for="t in filtered"
            :key="t.title"
            :aria-pressed="t === choice"
            :class="{ 'blank-choice': t === empty }"
            @click="selected = t.title"
          >
            <FilePlus2 v-if="t === empty" :size="15" />
            <span>{{ t.title }}</span>
            <Check v-if="t === choice" :size="15" />
          </button>
          <p v-if="!choice">
            没有找到模板。
            <button type="button" @click="query = ''">清空筛选</button>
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
        <small>工作流名称用于区分草稿。权重名称在「保存与输出」中设置。</small>
      </div>
    </div>
    <template #footer>
      <span class="previous" :title="doc.name">创建后可撤销，返回「{{ doc.name }}」</span>
      <button class="outline" @click="startOpen = false">取消</button>
      <button class="primary" :disabled="!graph || pageBusy || readonly" @click="create">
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
  max-height: min(405px, 52dvh);
  margin-top: 8px;
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 2px;
}
.choices > button {
  flex: none;
  min-height: 35px;
  width: 100%;
  justify-content: flex-start;
  font-size: 13px;
  padding: 7px 8px;
  gap: 6px;
  text-align: left;
  white-space: normal;
}
.choices button.blank-choice {
  margin-bottom: 5px;
  border: 1px solid var(--line);
}
.choices span {
  flex: 1;
}
.choices [aria-pressed='true'] {
  color: white;
  background: var(--klein);
  box-shadow: 2px 2px var(--offset);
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
    max-height: 134px;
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
