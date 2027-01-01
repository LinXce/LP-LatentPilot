<script setup lang="ts">
import KeyHint from './ui/KeyHint.vue'
import StatusMessages from './ui/StatusMessages.vue'
import { motion } from './theme'
import ComparisonDialog from './run/ComparisonDialog.vue'
import { comparisonNode } from './run/state'
import { computed, ref, watch, onMounted, onBeforeUnmount } from 'vue'
import {
  Save,
  Undo2,
  Redo2,
  PanelLeft,
  PanelRight,
  CircleCheck,
  ArrowLeft,
  CopyPlus,
  Layers,
  Check,
  ListVideo,
  RotateCw,
} from '@lucide/vue'
import RunPanel from './run/RunPanel.vue'
import { panel, expanded, activeCount, paused, pending, busy, enqueue } from './run/state'
import QueueCue from './run/QueueCue.vue'
import ResourceLibrary from './library/ResourceLibrary.vue'
import { opened, resourcePage, titles, pageBusy } from './library/state'
import NavRail from './ui/NavRail.vue'
import PaneDivider from './ui/PaneDivider.vue'
import { usePaneWidths } from './ui/usePaneWidths'
import WindowControls from './ui/WindowControls.vue'
import { isDesktop, drag, closePrompt, serviceClosing } from './desktop'
import CloseDialog from './ui/CloseDialog.vue'
import ExitProgress from './ui/ExitProgress.vue'
import WorkflowMenu from './ui/WorkflowMenu.vue'
import WorkflowPages from './ui/WorkflowPages.vue'
import SaveWorkflowDialogs from './ui/SaveWorkflowDialogs.vue'
import { saveWorkflow } from './library/workflowSave'
import { modified } from './flow/pages'
import { checkRestoredPages } from './flow/restoredPages'
import SettingsDialog from './ui/SettingsDialog.vue'
import NativeImport from './ui/NativeImport.vue'
import CheckDialog from './ui/CheckDialog.vue'
import TuningDialog from './ui/TuningDialog.vue'
import { closeTuning, tuningNode } from './ui/useTuning'
import { showCheck, importDialog, canPreview } from './flow/preflight'
import { ListChecks } from '@lucide/vue'
import {
  targets,
  chosen,
  previewTarget,
  runTarget,
  startOpen,
  prepareOpen,
  attention,
  reviewOrCheck,
  selectTarget,
} from './ui/setup'
import StartWorkflow from './ui/StartWorkflow.vue'
import PrepareDialog from './ui/PrepareDialog.vue'
import Canvas from './ui/Canvas.vue'
import TrainingPanel from './ui/TrainingPanel.vue'
import Library from './ui/Library.vue'
import Inspector from './ui/Inspector.vue'
import {
  doc,
  focus,
  selected,
  canUndo,
  canRedo,
  undo,
  copy,
  paste,
  activePage,
  remove,
  library,
  inspector,
  parameterMode,
  saved,
  selectionEdge,
  groupSelection,
  readonly,
  inspecting,
  leaveSnapshot,
} from './flow/editor'
import { derive, creating } from './run/history'
import { toast, online, connecting, reason, reconnect, snapshot } from './client'
const settings = ref<'appearance' | 'service'>()
const board = ref<InstanceType<typeof Canvas>>()
const resumeView = ref(false)
function openParameters() {
  resumeView.value = true
  parameterMode.value = true
}
function showCanvas() {
  if (!parameterMode.value) return
  parameterMode.value = false
  if (innerWidth < 900) inspector.value = false
}
watch(activePage, () => {
  expanded.value = false
})
watch([activePage, readonly], closeTuning)
watch(focus, ({ fit }) => {
  if (parameterMode.value && fit) resumeView.value = false
})
function hideLibrary() {
  if (innerWidth < 900) library.value = false
}
function place(k: string) {
  board.value?.place(k)
  hideLibrary()
}
function saveKey(e: KeyboardEvent) {
  if (!(e.ctrlKey || e.metaKey) || e.altKey || e.key.toLowerCase() !== 's') return
  e.preventDefault()
  if (
    e.repeat ||
    e.isComposing ||
    document.querySelector('dialog[open]') ||
    resourcePage.value ||
    readonly.value
  )
    return
  // The tab menu can target a different page from the visible editor.
  if (e.target instanceof Element && e.target.closest('.file-menu, .workflow-page-menu')) return
  // Commit the currently focused number, prompt or inline name before capture.
  if (e.target instanceof HTMLElement && e.target.matches('input,textarea,select,[contenteditable]'))
    e.target.blur()
  void saveWorkflow(e.shiftKey)
}
function keydown(e: KeyboardEvent) {
  // A dialog button can disappear after a successful action. A key arriving
  // before focus is restored must not edit the background graph.
  if (e.target === document.body && document.querySelector('dialog[open]')) return
  if (e.isComposing || e.defaultPrevented || e.target instanceof HTMLOptionElement) return
  if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === 'o') {
    e.preventDefault()
    if (!readonly.value && !pageBusy.value && !document.querySelector('dialog[open]'))
      startOpen.value = 'local'
    return
  }
  if (resourcePage.value) {
    if (e.key === 'Escape' && !pageBusy.value) opened.value = undefined
    if ((e.metaKey || e.ctrlKey) && e.key === ',') {
      e.preventDefault()
      settings.value = 'appearance'
    }
    return
  }
  if (expanded.value || (e.target instanceof Element && e.target.closest('.run-panel'))) {
    if (e.key === 'Escape' && !(e.target instanceof Element && e.target.closest('input,textarea,select')))
      expanded.value = false
    if ((e.metaKey || e.ctrlKey) && e.key === ',') {
      e.preventDefault()
      settings.value = 'appearance'
    }
    return
  }
  if (e.key === 'Escape') {
    if (parameterMode.value) {
      if (!(e.target instanceof Element && e.target.closest('input,textarea,select,[contenteditable]')))
        showCanvas()
      return
    }
    board.value?.cancel()
    toast.value = ''
    return
  }
  if (e.target instanceof Element && e.target.closest('input,textarea,select,[contenteditable]')) return
  const mod = e.metaKey || e.ctrlKey
  const k = e.key.toLowerCase()
  // A native selection (for example a log line) must keep the browser's copy action.
  if (mod && k === 'c' && window.getSelection()?.isCollapsed === false) return
  if (mod && k === ',') settings.value = 'appearance'
  else if (mod && k === 'z') undo(!e.shiftKey)
  else if (mod && k === 'y') undo(false)
  else if (parameterMode.value) return
  else if (mod && k === 'c') copy()
  else if (mod && k === 'v') paste()
  else if (mod && k === 'd') {
    copy()
    paste()
  } else if (mod && k === 'g') groupSelection(e.shiftKey)
  else if (mod && k === 'a') {
    selectionEdge.value = ''
    selected.value = doc.value.nodes.map((n) => n.id)
  } else if (k === 'delete' || k === 'backspace') remove()
  else if (!mod && k === 'f') board.value?.fitAll()
  else if (e.key === ' ' && !mod && !(e.target as Element)?.closest('button')) board.value?.menu()
  else return
  e.preventDefault()
}
const windowWidth = ref(innerWidth)
const paneStyle = usePaneWidths(windowWidth)
function adapt() {
  if (innerWidth < 1160 && windowWidth.value >= 1160) library.value = false
  if (innerWidth < 900 && windowWidth.value >= 900) inspector.value = false
  windowWidth.value = innerWidth
}
onMounted(() => {
  checkRestoredPages()
  reconnect()
  window.addEventListener('resize', adapt)
  window.addEventListener('keydown', saveKey, true)
  window.addEventListener('keydown', keydown)
})
onBeforeUnmount(() => {
  window.removeEventListener('resize', adapt)
  window.removeEventListener('keydown', saveKey, true)
  window.removeEventListener('keydown', keydown)
})
function closeSides() {
  library.value = false
  inspector.value = false
}
function openLibrary() {
  library.value = true
  if (innerWidth < 900) inspector.value = false
}
function openInspector() {
  inspector.value = true
  hideLibrary()
}
const queueLabel = computed(
  () => (paused.value ? '队列暂停' : '任务队列') + (activeCount.value ? ' · ' + activeCount.value : ''),
)
function togglePanel() {
  panel.value = !panel.value
}
</script>
<template>
  <div class="app" :class="{ desktop: isDesktop }" :style="paneStyle">
    <NavRail @settings="settings = 'appearance'" @canvas="showCanvas" />
    <div class="studio">
      <header class="topbar" :class="{ readonly }" @mousedown="drag">
        <template v-if="resourcePage">
          <button
            class="return-board"
            :title="parameterMode ? '返回训练面板' : '返回画布'"
            :aria-label="parameterMode ? '返回训练面板' : '返回画布'"
            :disabled="pageBusy"
            @click="opened = undefined"
          >
            <ArrowLeft />
          </button>
          <strong class="page-title">{{ titles[resourcePage] }}管理</strong>
          <div class="grow" />
        </template>
        <template v-else>
          <WorkflowMenu v-if="!readonly" />
          <template v-if="readonly">
            <span class="wide snapshot-label">只读快照 · {{ inspecting.slice(0, 7) }}</span>
            <button class="outline" @click="leaveSnapshot">回到草稿</button>
            <button
              aria-label="复制为新工作流"
              title="复制为新工作流"
              :disabled="creating || !online"
              @click="derive(inspecting)"
            >
              <CopyPlus />
              <span class="wide">复制为新工作流</span>
            </button>
          </template>
          <template v-else>
            <button
              class="quick-save"
              title="保存当前工作流 (Ctrl S)"
              aria-label="保存当前页签"
              :disabled="activePage.saving"
              @click="saveWorkflow()"
            >
              <Save />
            </button>
            <i class="separator wide" />
            <button class="wide" title="撤销 (Ctrl Z)" :disabled="!canUndo" @click="undo()">
              <Undo2 />
            </button>
            <button class="wide" title="重做 (Ctrl Y)" :disabled="!canRedo" @click="undo(false)">
              <Redo2 />
            </button>
            <WorkflowPages />
          </template>
          <div class="grow" />
          <select
            :disabled="readonly"
            aria-label="训练目标"
            v-if="targets.length > 1"
            class="choose-target"
            :title="chosen?.label || '训练目标'"
            :value="doc.target"
            @change="selectTarget(($event.target as HTMLSelectElement).value)"
          >
            <option value="" disabled>选择训练任务</option>
            <option v-for="(n, i) in targets" :key="n.id" :value="n.id">
              {{ n.label || '训练 ' + (i + 1) }}
            </option>
          </select>
          <button
            type="button"
            v-if="!readonly"
            class="prepare-link"
            aria-label="训练准备"
            aria-haspopup="dialog"
            :title="
              !runTarget
                ? '选择训练目标或从模板开始'
                : attention.length
                  ? '训练准备 · ' + attention.length + ' 项待核对'
                  : '训练准备 · 核对目录和常用参数'
            "
            @click="prepareOpen = true"
          >
            <ListChecks />
            <span>训练准备</span>
            <b v-if="runTarget && attention.length">{{ attention.length }}</b>
          </button>
          <button
            class="primary"
            :disabled="
              readonly ||
              !online ||
              !snapshot.capabilities.features.includes('checks') ||
              (!!previewTarget && !canPreview)
            "
            :title="
              previewTarget ? (canPreview ? '预览数据集' : '请连接支持数据预览的引擎') : '检查所选训练任务'
            "
            @click="reviewOrCheck"
          >
            <CircleCheck />
            {{ previewTarget ? '预览数据' : '预检' }}
          </button>
        </template>
        <WindowControls v-if="isDesktop" />
      </header>
      <div class="editing-deck" :class="{ 'focus-run': expanded }" :inert="!!resourcePage">
        <div id="workflow-editor" class="workspace" :key="activePage.key" :inert="expanded">
          <TrainingPanel v-if="parameterMode" @close="showCanvas" />
          <template v-else>
            <Transition name="dismiss" :css="motion"><Library v-if="library" @place="place" /></Transition>
            <PaneDivider v-if="library" pane="library" />
            <div v-if="library || inspector" class="shade" @click="closeSides"></div>
            <main>
              <Canvas ref="board" :resume="resumeView" />
              <button v-if="!library" title="打开节点库" class="hud expand-left" @click="openLibrary">
                <PanelLeft />
              </button>
              <button v-if="!inspector" title="打开参数" class="hud expand-right" @click="openInspector">
                <PanelRight />
              </button>
            </main>
            <Transition name="dismiss" :css="motion">
              <Inspector v-if="inspector" @expand="openParameters" />
            </Transition>
            <PaneDivider v-if="inspector" pane="inspector" />
          </template>
        </div>
        <RunPanel />
        <footer class="bar">
          <button
            class="panel-toggle"
            :aria-label="queueLabel"
            :title="queueLabel"
            :aria-expanded="panel"
            :class="{ running: activeCount, open: panel }"
            @click="togglePanel"
          >
            <ListVideo :size="16" />
            <span class="queue-title">{{ queueLabel }}</span>
          </button>
          <button
            class="retry"
            v-if="pending && !busy"
            @click="enqueue(false, true)"
            :title="'重试「' + pending.flow.name + '」的原提交，参数沿用提交时快照'"
          >
            <RotateCw :size="14" />
            重试提交
          </button>
          <QueueCue v-if="!pending" />
          <template v-if="!parameterMode">
            <span class="node-count">
              <Layers :size="14" />
              {{ doc.nodes.length }} 个节点
            </span>
            <span class="edge-count">{{ doc.edges.length }} 条连接</span>
            <span class="wide selection-count">
              <template v-if="selectionEdge">
                已选连接，按
                <KeyHint keys="Delete" />
                移除
              </template>
              <template v-else>
                {{ selected.length ? '已选 ' + selected.length + ' 个节点' : '双击画布搜索节点' }}
              </template>
            </span>
          </template>
          <StatusMessages v-if="!resourcePage" :key="activePage.key" :source="doc.engine" />
          <span v-if="saved && !readonly" class="wide save-state">
            <Check :size="13" />
            {{
              activePage.saving
                ? '正在保存…'
                : activePage.binding && !modified(activePage)
                  ? '已保存到工作流库'
                  : '草稿已缓存'
            }}
          </span>
          <button
            class="connection"
            :aria-label="connecting ? '连接中' : online ? '引擎已连接' : '离线编辑'"
            aria-haspopup="dialog"
            :title="reason || '本机资源与服务'"
            @click="settings = 'service'"
          >
            <i :class="{ lit: online }" />
            <span>{{ connecting ? '连接中' : online ? '引擎已连接' : '离线编辑' }}</span>
          </button>
        </footer>
      </div>
      <ResourceLibrary v-if="opened && !readonly" :key="resourcePage ?? 'popup'" />
      <footer v-if="resourcePage" class="bar resource-feedback">
        <StatusMessages />
      </footer>
    </div>
    <SaveWorkflowDialogs />
    <SettingsDialog v-if="settings" :initial="settings" @close="settings = undefined" />
    <NativeImport v-if="importDialog" />
    <StartWorkflow v-if="startOpen && !readonly" />
    <PrepareDialog
      :parameter-mode="parameterMode"
      v-if="prepareOpen && !readonly"
      @service="settings = 'service'"
    />
    <CheckDialog v-if="showCheck" :parameter-mode="parameterMode" />
    <TuningDialog v-if="tuningNode" :node="tuningNode" @close="closeTuning" />
    <ComparisonDialog v-if="comparisonNode" />
    <ExitProgress v-if="serviceClosing" :busy="serviceClosing === 'busy'" />
    <CloseDialog v-else-if="closePrompt" :key="closePrompt.id" :prompt="closePrompt" />
  </div>
</template>
