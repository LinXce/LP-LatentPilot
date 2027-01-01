<script setup lang="ts">
import KeyHint from './KeyHint.vue'
import { showLibrary } from '../library/state'
import { LibraryBig } from '@lucide/vue'
import { motion } from '../theme'
import { ref, watch } from 'vue'
import { ChevronDown, Download, FileInput, FilePlus2, FolderOpen, Redo2, Undo2 } from '@lucide/vue'
import { notify, online, snapshot } from '../client'
import { canRedo, canUndo, doc, edit, replace, save, undo } from '../flow/editor'
import { blank, readWorkflow } from '../flow/graph'
import { importDialog } from '../flow/preflight'
import WorkflowPicker from './WorkflowPicker.vue'
import { ListChecks } from '@lucide/vue'
import { prepareOpen } from './setup'
import { dismissOutside } from './menuDismiss'

const root = ref<HTMLElement>()
const trigger = ref<HTMLButtonElement>()
const picker = ref<HTMLInputElement>()
const nameField = ref<HTMLInputElement>()
const active = ref(false)
function rename() {
  if (!nameField.value) return
  const name = nameField.value.value.trim() || '未命名'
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
  cleanup(dismissOutside(root, outside))
})
async function loadFile(e: Event) {
  const input = e.target as HTMLInputElement
  try {
    const file = input.files?.[0]
    if (!file) return
    if (file.size > 2 * 1024 * 1024) throw Error('工作流超过 2 MiB')
    replace(readWorkflow(await file.text()))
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
    if (e.key.toLowerCase() === 's') {
      e.preventDefault()
      if (e.target === nameField.value) rename()
      save()
      close()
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
      :title="doc.name + ' · 工作流菜单'"
      :aria-expanded="active"
      :aria-controls="active ? 'file-menu' : undefined"
      @click="active = !active"
    >
      <span>{{ doc.name }}</span>
      <ChevronDown :size="15" />
    </button>
    <Transition name="dismiss" :css="motion">
      <div v-if="active" id="file-menu" class="file-menu" role="group" aria-label="工作流菜单">
        <div class="file-actions" @click="($event.target as Element).closest('button') && close()">
          <label>
            工作流名称
            <input ref="nameField" :value="doc.name" @change="rename" @keydown.enter="close" />
          </label>
          <button class="narrow-prepare" @click="prepareOpen = true">
            <ListChecks />
            训练准备
          </button>
          <button @click="replace(blank())">
            <FilePlus2 />
            空白工作流
          </button>
          <button @click="picker?.click()">
            <FolderOpen />
            打开工作流
          </button>
          <button
            :disabled="!online || !snapshot.capabilities.features.includes('native')"
            @click="importDialog = true"
          >
            <FileInput />
            导入原生配置
          </button>
          <button @click="showLibrary('workflow')">
            <LibraryBig />
            工作流管理
          </button>
          <button class="save" aria-label="另存工作流" @click="save()">
            <Download />
            另存工作流
            <KeyHint keys="Ctrl + S" />
          </button>
          <button class="small-action" :disabled="!canUndo" @click="undo()">
            <Undo2 />
            撤销
          </button>
          <button class="small-action" :disabled="!canRedo" @click="undo(false)">
            <Redo2 />
            重做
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
  min-width: 0;
}
.flowname {
  font-size: 14px;
  color: var(--fg);
  font-weight: 550;
  max-width: 100%;
  padding-inline: 10px;
  gap: 11px;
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
.flowname svg {
  color: var(--muted);
}
.file-menu {
  position: absolute;
  top: calc(100% + 8px);
  left: 0;
  width: 506px;
  display: grid;
  grid-template-columns: 199px minmax(0, 1fr);
  max-height: calc(100dvh - 74px);
  overflow: auto;
  overscroll-behavior: contain;
  border: 1px solid var(--border);
  background: var(--surface);
  box-shadow: 3px 3px var(--shadow);
  color: var(--fg);
  font-size: 13px;
}
.file-actions {
  background: var(--panel);
  border-right: 1px solid var(--line);
  padding: 12px 10px;
}
.file-actions label {
  display: grid;
  gap: 6px;
  margin: 3px 6px 12px;
  font-weight: 600;
}
.file-actions input {
  font-weight: 400;
}
.file-actions button {
  display: flex;
  width: 100%;
  gap: 9px;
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
    width: 710px;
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
  .file-actions .key-hint {
    display: none;
  }
}
</style>
