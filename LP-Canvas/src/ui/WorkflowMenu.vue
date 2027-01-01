<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import KeyHint from './KeyHint.vue'
import { showLibrary } from '../library/state'
import { motion } from '../theme'
import { ref, watch } from 'vue'
import {
  ChevronDown,
  LibraryBig,
  ListChecks,
  Workflow,
  Save,
  CopyPlus,
  FileOutput,
  HardDrive,
  FileInput,
  FilePlus2,
  FolderOpen,
  Redo2,
  Undo2,
  FileUp,
} from '@lucide/vue'
import { notify, online, snapshot, toast } from '../client'
import { activePage, canRedo, canUndo, doc, edit, openPage, exportWorkflow, undo } from '../flow/editor'
import { saveWorkflow } from '../library/workflowSave'
import { blank } from '../flow/graph'
import { importLocal } from '../flow/workflowTransfer'
import { importDialog } from '../flow/preflight'
import WorkflowPicker from './WorkflowPicker.vue'
import { prepareOpen, startOpen } from './setup'
import { dismissOutside } from './menuDismiss'

const root = ref<HTMLElement>()
const trigger = ref<HTMLButtonElement>()
const picker = ref<HTMLInputElement>()
const nameField = ref<HTMLInputElement>()
const active = ref(false)
function rename() {
  if (!nameField.value) return
  const name = nameField.value.value.trim() || tx('未命名')
  nameField.value.value = name
  if (name !== doc.value.name) edit({ name })
}
function close(e?: KeyboardEvent) {
  if (e?.isComposing) return
  // Returning focus on Enter can otherwise also click the trigger and reopen the menu.
  e?.preventDefault()
  active.value = false
  trigger.value?.focus({ preventScroll: true })
}
function outside() {
  // A pointerdown can remove the input before the native change event fires.
  if (document.activeElement === nameField.value) rename()
  active.value = false
}
watch(active, (open, _, cleanup) => {
  if (!open) return
  toast.value = ''
  cleanup(dismissOutside(root, outside))
})
async function loadFile(e: Event) {
  const input = e.target as HTMLInputElement
  try {
    const file = input.files?.[0]
    if (!file) return
    const before = doc.value
    const next = await importLocal(file)
    if (before !== doc.value) throw Error(tx('当前画布已更改，请重新选择工作流文件'))
    openPage(next)
  } catch (err) {
    notify(err)
  } finally {
    input.value = ''
  }
}
function keydown(e: KeyboardEvent) {
  if (!active.value || e.isComposing) return
  if (e.ctrlKey || e.metaKey) {
    if (e.key === ',') return
    e.stopPropagation()
    if (e.key.toLowerCase() === 'o' && !e.shiftKey && !e.altKey) {
      e.preventDefault()
      if (e.target === nameField.value) rename()
      close()
      startOpen.value = 'local'
    } else if (e.key.toLowerCase() === 's') {
      e.preventDefault()
      if (e.target === nameField.value) rename()
      close()
      if (!e.repeat && !e.altKey) void saveWorkflow(e.shiftKey)
    }
    return
  }
  e.stopPropagation()
  if (e.key === 'Escape') {
    e.preventDefault()
    if (nameField.value) nameField.value.value = doc.value.name
    close()
  } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    const options = [
      ...root.value!.querySelectorAll<HTMLElement>(
        '.file-menu input,.file-menu button:enabled:not([tabindex="-1"])',
      ),
    ].filter((el) => el.getClientRects().length > 0)
    if (!options.length) return
    e.preventDefault()
    const index = options.indexOf(e.target as HTMLElement)
    const delta = e.key === 'ArrowDown' ? 1 : -1
    const next = (Math.max(index, delta === 1 ? -1 : 0) + delta + options.length) % options.length
    options[next].focus()
  }
}
</script>
<template>
  <div ref="root" class="file" @keydown="keydown">
    <button
      ref="trigger"
      class="flowname"
      :aria-label="tx('工作流')"
      :title="tx('{0} · 工作流菜单', doc.name)"
      :aria-expanded="active"
      :aria-controls="active ? 'file-menu' : undefined"
      @click="active = !active"
    >
      <Workflow class="menu-icon" :size="17" />
      <span>{{ tx('工作流') }}</span>
      <ChevronDown class="menu-arrow" :size="15" />
    </button>
    <Transition name="dismiss" :css="motion">
      <div v-if="active" id="file-menu" class="file-menu" role="group" :aria-label="tx('工作流菜单')">
        <div class="file-actions" @click="($event.target as Element).closest('button') && close()">
          <label>
            {{ tx('工作流名称') }}
            <input ref="nameField" :value="doc.name" @change="rename" @keydown.enter="close" />
          </label>
          <button class="narrow-prepare" @click="prepareOpen = true">
            <ListChecks />
            {{ tx('训练准备') }}
          </button>
          <button @click="openPage(blank())">
            <FilePlus2 />
            {{ tx('空白工作流') }}
          </button>
          <button
            :aria-label="tx('打开工作流')"
            aria-haspopup="dialog"
            aria-keyshortcuts="Control+o Meta+o"
            @click="startOpen = 'local'"
          >
            <FolderOpen />
            {{ tx('打开工作流') }}
            <KeyHint keys="Ctrl + O" />
          </button>
          <button :title="tx('从 .lpflow.json 或 .json 文件导入画布')" @click="picker?.click()">
            <FileUp />
            {{ tx('导入工作流') }}
          </button>
          <button
            :disabled="!online || !snapshot.capabilities.features.includes('native')"
            @click="importDialog = true"
          >
            <FileInput />
            {{ tx('导入原生配置') }}
          </button>
          <button @click="showLibrary('workflow')">
            <LibraryBig />
            {{ tx('工作流管理') }}
          </button>
          <button
            class="save"
            :aria-label="tx('保存工作流')"
            aria-keyshortcuts="Control+s Meta+s"
            @click="saveWorkflow()"
            :disabled="activePage.saving"
          >
            <Save />
            {{ tx('保存') }}
            <KeyHint keys="Ctrl + S" />
          </button>
          <button
            class="save-as"
            :aria-label="tx('另存为工作流')"
            aria-keyshortcuts="Control+Shift+s Meta+Shift+s"
            @click="saveWorkflow(true)"
            :disabled="activePage.saving"
          >
            <CopyPlus />
            {{ tx('另存为') }}
            <KeyHint keys="Ctrl + Shift + S" />
          </button>
          <button
            class="export-workflow"
            :aria-label="tx('导出工作流')"
            :title="tx('用资源库名称替代本机路径。保留提示词，移除单图调整、任务编号和本机草稿')"
            @click="exportWorkflow()"
          >
            <FileOutput />
            {{ tx('导出工作流') }}
            <span class="mode-hint">{{ tx('跨设备') }}</span>
          </button>
          <button
            class="local-workflow"
            :title="tx('保留本机授权路径和单图调整，仅用于本机')"
            @click="exportWorkflow(true)"
          >
            <HardDrive />
            {{ tx('导出本机副本') }}
          </button>
          <button class="small-action" :disabled="!canUndo" @click="undo()">
            <Undo2 />
            {{ tx('撤销') }}
          </button>
          <button class="small-action" :disabled="!canRedo" @click="undo(false)">
            <Redo2 />
            {{ tx('重做') }}
          </button>
        </div>
        <WorkflowPicker @opened="close" />
      </div>
    </Transition>
    <input ref="picker" type="file" hidden accept=".json" @change="loadFile" />
  </div>
</template>
<style scoped>
.file {
  position: relative;
  z-index: 1;
  flex-shrink: 0;
  min-width: 0;
}
.flowname {
  font-size: 14px;
  color: var(--fg);
  font-weight: 550;
  max-width: 100%;
  padding-inline: 10px;
  gap: 8px;
}
.flowname[aria-expanded='true'] {
  background: var(--raised);
  color: var(--a);
}
.flowname span {
  max-width: 31vw;
  overflow: hidden;
  text-overflow: ellipsis;
}
.flowname .menu-arrow {
  color: var(--muted);
}
.flowname .menu-icon {
  display: none;
}
.file-menu {
  position: absolute;
  top: calc(100% + 8px);
  left: 0;
  width: min(590px, calc(100vw - 84px));
  display: grid;
  grid-template-columns: 216px minmax(0, 1fr);
  max-height: calc(100dvh - 74px);
  overflow: auto;
  overscroll-behavior: contain;
  border: 1px solid var(--line);
  border-radius: var(--radius-card);
  background: var(--surface);
  box-shadow: var(--shadow-pop);
  color: var(--fg);
  font-size: 13px;
}
.file-actions {
  background: var(--panel);
  border-right: 1px solid var(--line);
  padding: 16px 8px;
}
.file-actions label {
  display: grid;
  gap: 8px;
  margin: 0 8px 8px;
  font-weight: 600;
}
.file-actions input {
  font-weight: 400;
}
.file-actions button {
  display: flex;
  width: 100%;
  gap: 8px;
  min-height: 36px;
  justify-content: flex-start;
  padding-inline: 8px;
}
.file-actions svg {
  width: 16px;
  height: 16px;
  color: var(--muted);
}
.file-actions .key-hint {
  margin-left: auto;
}
.mode-hint {
  margin-left: auto;
  color: var(--muted);
  font-size: 11px;
}
.file-actions .save-as {
  gap: 6px;
}
.file-actions .narrow-prepare {
  display: none;
}
@media (max-width: 580px) {
  .file-actions .narrow-prepare {
    display: flex;
  }
}
.file-actions .small-action {
  display: none;
}
@media (min-width: 960px) {
  .file-menu {
    width: 728px;
  }
}
@media (max-width: 899px) {
  .file-actions .small-action {
    display: inline-flex;
    width: 50%;
  }
}
@media (max-width: 600px) {
  .flowname {
    padding: 6px 5px;
    gap: 4px;
  }
  .flowname span {
    max-width: 44vw;
  }
  .file-menu {
    position: fixed;
    top: 51px;
    inset-inline: 8px;
    width: auto;
    max-height: calc(100dvh - 64px);
    grid-template-columns: minmax(0, 1fr);
  }
  .file-actions {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    border: 0;
    border-bottom: 1px solid var(--line);
    padding-block: 9px;
  }
  .file-actions label {
    grid-column: 1 / -1;
    grid-template-columns: auto minmax(0, 1fr);
    align-items: center;
    margin: 2px 4px 7px;
  }
  .file-actions .small-action {
    width: 100%;
  }
  .file-actions .key-hint,
  .mode-hint {
    display: none;
  }
}
@media (max-width: 560px) {
  .file {
    min-width: 32px;
  }
  .flowname {
    width: 32px;
    height: 34px;
  }
  .flowname .menu-icon {
    display: block;
  }
  .flowname span,
  .flowname .menu-arrow {
    display: none;
  }
}
</style>
