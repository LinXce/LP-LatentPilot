<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { CopyPlus, FolderOpen, SquarePen, History } from '@lucide/vue'
import { api, notify, snapshot } from '../client'
import type { Page } from '../flow/pages'
import { available, canVersion, opened } from '../library/state'
import { saveWorkflow } from '../library/workflowSave'
import KeyHint from './KeyHint.vue'
import { dismissOutside } from './menuDismiss'

const props = defineProps<{ page: Page; anchor: HTMLElement }>()
const emit = defineEmits<{ close: []; rename: [page: Page] }>()
const root = ref<HTMLElement>()
const supportsFolder = computed(
  () =>
    available.value &&
    snapshot.value.capabilities.workflow_folder &&
    snapshot.value.capabilities.features.includes('workflow_files'),
)
const folderAvailable = computed(() => supportsFolder.value && props.page.binding && !props.page.saving)
const dismiss = () => emit('close')
let cleanup: (() => void) | undefined

function close() {
  dismiss()
  props.anchor.focus({ preventScroll: true })
}
function rename() {
  if (props.page.saving) return
  dismiss()
  emit('rename', props.page)
}
function save(asCopy: boolean) {
  if (props.page.saving || !available.value) return
  close()
  void saveWorkflow(asCopy, props.page)
}
function versions() {
  const binding = props.page.binding
  if (!canVersion.value || !binding || props.page.saving) return
  close()
  opened.value = { kind: 'workflow', page: true, versions: binding.id }
}
async function openFolder() {
  const binding = props.page.binding
  if (!folderAvailable.value || !binding) return
  close()
  try {
    await api('/library/open-folder', { id: binding.id }, false, AbortSignal.timeout(10000))
  } catch (e) {
    notify(e)
  }
}
function keydown(e: KeyboardEvent) {
  if (e.isComposing || e.altKey) return
  if (e.metaKey || e.ctrlKey) {
    if (e.key.toLowerCase() === 's') {
      e.preventDefault()
      if (!e.repeat) save(e.shiftKey)
    }
    return
  }
  if (e.key === 'Escape' || e.key === 'Tab') {
    e.preventDefault()
    close()
  } else if (e.key === 'F2') {
    e.preventDefault()
    rename()
  } else if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) {
    e.preventDefault()
    const items = [...root.value!.querySelectorAll<HTMLButtonElement>('button:enabled')]
    const index = items.indexOf(e.target as HTMLButtonElement)
    const step = e.key === 'ArrowUp' ? -1 : 1
    const next =
      e.key === 'Home'
        ? 0
        : e.key === 'End'
          ? items.length - 1
          : (index + step + items.length) % items.length
    items[next]?.focus()
  }
}
onMounted(() => {
  const el = root.value!
  const tab = props.anchor.getBoundingClientRect()
  const fit = (at: number, limit: number) => Math.max(6, Math.min(at, limit - 6))
  el.style.left = fit(tab.left, innerWidth - el.offsetWidth) + 'px'
  el.style.top = fit(tab.bottom + 5, innerHeight - el.offsetHeight) + 'px'
  el.querySelector<HTMLButtonElement>('button:enabled')?.focus({ preventScroll: true })
  cleanup = dismissOutside(root, dismiss)
  window.addEventListener('blur', dismiss)
  window.addEventListener('resize', dismiss)
})
onBeforeUnmount(() => {
  cleanup?.()
  window.removeEventListener('blur', dismiss)
  window.removeEventListener('resize', dismiss)
})
</script>

<template>
  <div
    ref="root"
    role="menu"
    :aria-label="tx('工作流操作 · {0}', page.flow.name)"
    class="pop workflow-page-menu"
    @keydown.stop="keydown"
    @contextmenu.prevent
  >
    <button
      type="button"
      role="menuitem"
      :aria-label="tx('重命名')"
      aria-keyshortcuts="F2"
      :disabled="page.saving"
      @click="rename"
    >
      <SquarePen :size="16" />
      {{ tx('重命名') }}
      <KeyHint keys="F2" />
    </button>
    <button
      type="button"
      role="menuitem"
      :aria-label="tx('另存为')"
      aria-haspopup="dialog"
      aria-keyshortcuts="Control+Shift+s Meta+Shift+s"
      :title="available ? tx('将此页签另存为独立副本') : tx('请先连接本机工作流库')"
      :disabled="!available || page.saving"
      @click="save(true)"
    >
      <CopyPlus :size="16" />
      {{ tx('另存为') }}
      <KeyHint keys="Ctrl + Shift + S" />
    </button>
    <button
      v-if="canVersion"
      type="button"
      role="menuitem"
      :disabled="!page.binding || page.saving"
      :title="page.binding ? tx('保存草稿版本、比较参数或回退') : tx('请先将此工作流保存到本机')"
      @click="versions"
    >
      <History :size="16" />
      {{ tx('版本管理') }}
    </button>
    <div role="separator" />
    <button
      type="button"
      role="menuitem"
      :disabled="!folderAvailable"
      :title="
        !supportsFolder
          ? tx('需要连接支持文件定位的本机引擎')
          : !page.binding
            ? tx('请先保存此工作流，再定位文件')
            : page.saving
              ? tx('正在保存工作流')
              : tx('在资源管理器中选中此页签已保存的 .lpflow.json 文件')
      "
      @click="openFolder"
    >
      <FolderOpen :size="16" />
      {{ tx('打开本地文件夹') }}
    </button>
  </div>
</template>

<style scoped>
.workflow-page-menu {
  position: fixed;
  width: min(236px, 100vw - 12px);
  max-height: calc(100dvh - 12px);
  padding: 5px;
  overscroll-behavior: contain;
}
.workflow-page-menu button {
  display: flex;
  width: 100%;
  min-height: 34px;
  justify-content: flex-start;
  gap: 9px;
  padding-inline: 9px;
}
.workflow-page-menu button:focus-visible {
  outline-offset: -2px;
  background: var(--raised);
  color: var(--a);
}
.workflow-page-menu svg {
  color: var(--muted);
}
.workflow-page-menu :is(:enabled:hover, :focus-visible) svg {
  color: var(--a);
}
.key-hint {
  margin-left: auto;
}
[role='separator'] {
  border-top: 1px solid var(--line);
  margin: 4px 7px;
}
@media (max-width: 240px) {
  .key-hint {
    display: none;
  }
}
</style>
