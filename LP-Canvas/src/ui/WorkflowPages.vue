<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { tabIndex } from './menuNavigation'
import { nextTick, ref, shallowRef, watch } from 'vue'
import { usePageStrip } from './usePageStrip'
import { Plus, Workflow, X, ChevronLeft, ChevronRight, LoaderCircle } from '@lucide/vue'
import { activePage, pages, switchPage, edit } from '../flow/editor'
import { draftInput, trackDraftInput } from '../flow/draftInput'
import { modified, type Page } from '../flow/pages'
import { requestClose } from '../library/workflowSave'
import { startOpen } from './setup'
import WorkflowPageMenu from './WorkflowPageMenu.vue'

const rename = ref<HTMLInputElement[]>()
const editing = ref('')
const draftName = ref('')
function unsaved(page: Page) {
  return modified(page) || (page === activePage.value && !!draftInput.value)
}
const menu = shallowRef<{ page: Page; anchor: HTMLElement }>()
const { previous, more, overflow, reveal, slide, scroll } = usePageStrip(() => {
  menu.value = undefined
})
function openMenu(page: Page, e: MouseEvent | KeyboardEvent) {
  const anchor = (e.currentTarget as HTMLElement)
    .closest('.workflow-page')
    ?.querySelector<HTMLElement>('.page-tab')
  if (!anchor) return // Keep the native editing menu on a name input.
  e.preventDefault()
  if (page.saving) return
  menu.value = { page, anchor }
}
async function beginRename(page: Page) {
  if (page.saving) return
  if (page !== activePage.value) {
    switchPage(page)
    await nextTick()
  }
  if (page !== activePage.value || page.saving) return
  draftName.value = page.flow.name
  editing.value = page.key
  nextTick(() => rename.value?.[0]?.select())
}
function finishRename(page: Page, e: Event) {
  if (page.key !== editing.value) return
  editing.value = ''
  const name = (e.target as HTMLInputElement).value.trim()
  if (page === activePage.value && name && name !== page.flow.name) edit({ name })
}
function renameKey(e: KeyboardEvent) {
  if (e.isComposing || (e.key !== 'Enter' && e.key !== 'Escape')) return
  e.preventDefault()
  if (e.key === 'Escape') editing.value = ''
  else (e.target as HTMLInputElement).blur()
  nextTick(() => reveal(true))
}
function keydown(e: KeyboardEvent, index: number) {
  if (e.isComposing || e.altKey || e.ctrlKey || e.metaKey) return
  if (e.key === 'ContextMenu' || (e.shiftKey && e.key === 'F10')) {
    openMenu(pages.value[index], e)
    return
  }
  switch (e.key) {
    case 'F2':
      e.preventDefault()
      beginRename(pages.value[index])
      return
    case 'Delete': {
      e.preventDefault()
      if (e.repeat) return
      const page = pages.value[index]
      requestClose(page)
      if (!pages.value.includes(page))
        nextTick(() => {
          if (document.activeElement === document.body) reveal(true)
        })
      return
    }
  }
  const next = tabIndex(e.key, index, pages.value.length)
  if (next === undefined) return
  e.preventDefault()
  switchPage(pages.value[next])
  nextTick(() => reveal(true))
}
watch(
  [activePage, pages, () => activePage.value.flow.name],
  () => {
    editing.value = ''
    reveal()
  },
  { flush: 'post' },
)
watch([activePage, pages], () => (menu.value = undefined))
</script>

<template>
  <div class="workflow-pages">
    <button
      class="page-scroll"
      v-if="previous || more"
      :title="tx('向前滚动页签')"
      :disabled="!previous"
      @click="slide(-1)"
    >
      <ChevronLeft :size="15" />
    </button>
    <div
      class="page-list"
      role="tablist"
      :aria-label="tx('已打开的工作流')"
      ref="list"
      @scroll="overflow"
      @wheel="scroll"
    >
      <div
        v-for="(page, i) in pages"
        class="workflow-page"
        :key="page.key"
        role="presentation"
        :class="{ current: page === activePage, modified: unsaved(page), targeted: page === menu?.page }"
        @contextmenu="openMenu(page, $event)"
        @auxclick.middle.prevent="requestClose(page)"
      >
        <input
          v-if="editing === page.key"
          ref="rename"
          :aria-label="tx('重命名工作流')"
          maxlength="120"
          v-model="draftName"
          @keydown="renameKey"
          @input="trackDraftInput"
          @blur="finishRename(page, $event)"
        />
        <button
          v-else
          role="tab"
          class="page-tab"
          :aria-selected="page === activePage"
          :aria-label="page.flow.name"
          :aria-description="unsaved(page) ? tx('有未保存修改') : undefined"
          :title="
            tx(
              '{0} · 双击重命名，右键查看更多操作',
              page.flow.name + (unsaved(page) ? tx(' · 未保存') : ''),
            )
          "
          aria-haspopup="menu"
          :aria-expanded="page === menu?.page"
          :tabindex="page === activePage ? 0 : -1"
          aria-controls="workflow-editor"
          @click="switchPage(page)"
          @dblclick="beginRename(page)"
          @keydown="keydown($event, i)"
        >
          <component
            :is="page.saving ? LoaderCircle : Workflow"
            :size="14"
            :class="{ saving: page.saving }"
          />
          <span class="page-name">{{ page.flow.name }}</span>
          <i v-if="unsaved(page)" class="dirty" aria-hidden="true"></i>
        </button>
        <button
          class="close-page"
          :title="tx('关闭「{0}」', page.flow.name)"
          :disabled="page.saving"
          :aria-label="tx('关闭页签 {0}', page.flow.name)"
          @click="requestClose(page)"
        >
          <X :size="13" />
        </button>
      </div>
    </div>
    <button
      class="page-scroll"
      v-if="previous || more"
      :title="tx('向后滚动页签')"
      :disabled="!more"
      @click="slide(1)"
    >
      <ChevronRight :size="15" />
    </button>
    <button
      class="new-page"
      :aria-label="tx('新建工作流页签')"
      :title="tx('新建工作流页签')"
      @click="startOpen = 'templates'"
    >
      <Plus :size="17" />
    </button>
  </div>
  <Teleport to="body">
    <WorkflowPageMenu
      v-if="menu"
      :key="menu.page.key"
      v-bind="menu"
      @close="menu = undefined"
      @rename="beginRename"
    />
  </Teleport>
</template>

<style scoped>
.workflow-pages,
.page-list,
.workflow-page {
  display: flex;
  align-items: center;
  min-width: 0;
}
.workflow-pages {
  color: var(--muted);
  font-size: 13px;
  max-width: 100%;
  margin-inline: 8px 16px;
  /* Keep the add control adjacent to the last tab, including short titles. */
  gap: 3px;
}
.page-list {
  overflow-x: auto;
  overscroll-behavior: contain;
  scrollbar-width: none;
  gap: 4px;
}
.workflow-page {
  flex: none;
  background: transparent;
  border-radius: var(--radius);
  border: 1px solid transparent;
  padding-right: 4px;
  height: 36px;
  max-width: 100%;
  transition:
    border-color 0.14s,
    background 0.14s;
}
.workflow-page:hover {
  background: var(--raised);
}
.workflow-page.current {
  background: var(--active);
  color: var(--a);
  font-weight: 600;
}
.workflow-page.targeted {
  border-color: var(--a);
  color: var(--a);
}
.page-tab {
  min-width: 0;
  /* A percentage inside min() is ignored during the strip's intrinsic sizing.
     Cap the title here so clipped text never reserves space before the plus. */
  max-width: 177px;
  height: 100%;
  padding-inline: 8px 4px;
}
.workflow-page .page-tab:hover {
  background: transparent;
}
.page-name {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
}
.dirty {
  width: 6px;
  height: 6px;
  flex: none;
  background: var(--a);
  border-radius: 50%;
}
.workflow-page input {
  width: 157px;
  min-width: 0;
  margin-left: 4px;
  padding: 2px 5px;
  font-weight: 400;
}
.close-page {
  width: 22px;
  height: 22px;
  border-radius: var(--radius-sm);
  padding: 2px;
  flex: none;
  color: var(--muted);
}
.close-page:hover {
  background: var(--surface);
  color: var(--fg);
}
.workflow-page button:focus-visible {
  outline-offset: -2px;
}
.page-scroll,
.new-page {
  flex: none;
}
.page-scroll {
  padding-inline: 2px;
}
.saving {
  animation: turn 1s linear infinite;
}
@keyframes turn {
  to {
    transform: rotate(360deg);
  }
}
@media (max-width: 960px) {
  .workflow-pages {
    position: absolute;
    inset-inline: 0;
    top: 100%;
    margin: 0;
    border-block: 1px solid var(--line);
    padding-inline: 8px;
    height: 41px;
    background: var(--panel);
  }
  .workflow-page {
    height: 31px;
  }
}
@media (prefers-reduced-motion: reduce) {
  .saving {
    animation: none;
  }
}
</style>
