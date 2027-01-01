<script setup lang="ts">
import ComparisonDialog from './run/ComparisonDialog.vue'
import { comparisonNode } from './run/state'
import { computed, ref, onMounted, onBeforeUnmount } from 'vue'
import {
  Undo2,
  Redo2,
  PanelLeft,
  PanelRight,
  Download,
  FolderOpen,
  ChevronDown,
  FilePlus2,
  CircleCheck,
  Workflow,
  FileInput,
  Save,
  Layers,
  Check,
} from '@lucide/vue'
import { ListVideo, RotateCw } from '@lucide/vue'
import RunPanel from './run/RunPanel.vue'
import { panel, activeCount, paused, refresh, pending, busy, enqueue } from './run/state'
import ServiceSettings from './ui/ServiceSettings.vue'
import NativeImport from './ui/NativeImport.vue'
import CheckDialog from './ui/CheckDialog.vue'
import { showCheck, preflight, importDialog, canPreview } from './flow/preflight'
import Canvas from './ui/Canvas.vue'
import Library from './ui/Library.vue'
import Inspector from './ui/Inspector.vue'
import PixelGlyph from './ui/PixelGlyph.vue'
import { theme, setTheme } from './theme'
import {
  doc,
  edit,
  replace,
  selected,
  canUndo,
  canRedo,
  undo,
  copy,
  paste,
  save,
  remove,
  library,
  inspector,
  saved,
  selectionEdge,
  groupSelection,
  readonly,
  inspecting,
  leaveSnapshot,
} from './flow/editor'
import { derive, creating } from './run/history'
import { availableTemplates } from './flow/templates'
import { blank, readWorkflow } from './flow/graph'
import { notify, toast, online, connecting, reason, reconnect, snapshot } from './client'
const version = __CANVAS_VERSION__
const settings = ref(false)
const files = ref(false),
  board = ref<InstanceType<typeof Canvas>>(),
  picker = ref<HTMLInputElement>()
const targets = computed(() => doc.value.nodes.filter((n) => n.kind === 'train'))
const chosen = computed(() => targets.value.find((n) => n.id === doc.value.target))
const previewTarget = computed(() => {
  if (targets.value.length) return
  const previews = doc.value.nodes.filter((n) => n.kind === 'preview')
  return (
    previews.find((n) => selected.value.includes(n.id)) ?? (previews.length === 1 ? previews[0] : undefined)
  )
})
const mismatched = computed(
  () => doc.value.engine && doc.value.engine !== snapshot.value.capabilities.engine_version,
)
function ifSmall() {
  if (innerWidth < 900) inspector.value = false
}
function hideLibrary() {
  if (innerWidth < 900) library.value = false
}
function place(k: string) {
  board.value?.place(k)
  if (innerWidth < 900) library.value = false
}
async function loadFile(e: Event) {
  const input = e.target as HTMLInputElement
  try {
    if (input.files?.length) {
      if (input.files[0].size > 2 * 1024 * 1024) throw Error('工作流超过 2 MiB')
      replace(readWorkflow(await input.files[0].text()))
    }
  } catch (err) {
    notify(err)
  } finally {
    input.value = ''
    files.value = false
  }
}
function keydown(e: KeyboardEvent) {
  if (e.key === 'Escape') {
    files.value = false
    board.value?.cancel()
    toast.value = ''
    return
  }
  if (e.target instanceof Element && e.target.closest('input,textarea,select,[contenteditable]')) return
  const mod = e.metaKey || e.ctrlKey
  const k = e.key.toLowerCase()
  // A native selection (for example a log line) must keep the browser's copy action.
  if (mod && k === 'c' && window.getSelection()?.isCollapsed === false) return
  if (mod && k === 's') save()
  else if (mod && k === 'z') undo(!e.shiftKey)
  else if (mod && k === 'y') undo(false)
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
let previousWidth = innerWidth
function adapt() {
  if (innerWidth < 1160 && previousWidth >= 1160) library.value = false
  if (innerWidth <= 900 && previousWidth > 900) inspector.value = false
  previousWidth = innerWidth
}
onMounted(() => {
  reconnect()
  window.addEventListener('resize', adapt)
  window.addEventListener('keydown', keydown)
})
onBeforeUnmount(() => {
  window.removeEventListener('resize', adapt)
  window.removeEventListener('keydown', keydown)
})
function closeSides() {
  library.value = false
  inspector.value = false
}
function openLibrary() {
  library.value = true
  ifSmall()
}
function openInspector() {
  inspector.value = true
  hideLibrary()
}
function togglePanel() {
  panel.value = !panel.value
  if (panel.value) void refresh()
}
</script>
<template>
  <div class="app" @pointerdown="!($event.target as Element).closest('.file') && (files = false)">
    <header class="topbar">
      <div class="brand">
        <img src="/mark.svg" width="34" alt="" />
        <strong>LP Canvas</strong>
      </div>
      <div v-if="!readonly" class="file">
        <button class="flowname" @click="files = !files">
          <span>{{ doc.name }}</span>
          <ChevronDown :size="15" />
        </button>
        <div
          v-if="files"
          class="pop file-menu"
          @click="($event.target as Element).closest('button') && (files = false)"
        >
          <input
            :value="doc.name"
            aria-label="工作流名称"
            @change="edit({ name: ($event.target as HTMLInputElement).value.trim() || '未命名' })"
          />
          <button @click="replace(blank())">
            <FilePlus2 />
            空白工作流
          </button>
          <button
            v-for="t in availableTemplates(snapshot.capabilities.features)"
            :key="t.title"
            @click="replace(t.create())"
          >
            <Workflow />
            {{ t.title }}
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
          <button @click="save()">
            <Download />
            另存工作流
          </button>
        </div>
        <input ref="picker" type="file" hidden accept=".json" @change="loadFile" />
      </div>
      <template v-if="readonly">
        <span class="wide snapshot-label">只读快照 · {{ inspecting.slice(0, 7) }}</span>
        <button class="outline" @click="leaveSnapshot">回到草稿</button>
        <button class="wide" :disabled="creating || !online" @click="derive(inspecting)">
          复制为新工作流
        </button>
      </template>
      <template v-else>
        <button class="save wide" title="另存工作流 (Ctrl S)" @click="save"><Save :size="16" /></button>
        <i class="separator wide" />
        <button class="wide" title="撤销 (Ctrl Z)" :disabled="!canUndo" @click="undo()"><Undo2 /></button>
        <button class="wide" title="重做 (Ctrl Y)" :disabled="!canRedo" @click="undo(false)">
          <Redo2 />
        </button>
      </template>
      <div class="grow" />
      <button class="connection" :title="reason || '本机资源与服务'" @click="settings = true">
        <i :class="{ lit: online }" />
        {{ connecting ? '连接中' : online ? '引擎已连接' : '离线编辑' }}
      </button>
      <div role="group" aria-label="显示主题" class="theme-switch">
        <button
          aria-label="浅色主题"
          title="浅色主题"
          :aria-pressed="theme === 'light'"
          @click="setTheme('light')"
        >
          <PixelGlyph name="sun" />
          <span>LIGHT</span>
        </button>
        <button
          aria-label="深色主题"
          title="深色主题"
          :aria-pressed="theme === 'dark'"
          @click="setTheme('dark')"
        >
          <PixelGlyph name="moon" />
          <span>DARK</span>
        </button>
      </div>
      <select
        :disabled="readonly"
        aria-label="训练目标"
        v-if="targets.length > 1"
        class="choose-target"
        :value="doc.target"
        @change="edit({ target: ($event.target as HTMLSelectElement).value })"
      >
        <option value="" disabled>选择训练任务</option>
        <option v-for="(n, i) in targets" :key="n.id" :value="n.id">
          {{ n.label || '训练 ' + (i + 1) }}
        </option>
      </select>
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
        @click="previewTarget ? preflight('preview', previewTarget.id) : preflight()"
      >
        <CircleCheck />
        {{ previewTarget ? '预览数据' : '预检' }}
        <span v-if="targets.length > 1 && chosen" class="wide branch-label">
          {{ chosen.label || '训练 ' + (targets.indexOf(chosen) + 1) }}
        </span>
      </button>
    </header>
    <div v-if="mismatched" class="compat-message">
      来源引擎 {{ doc.engine }} · 当前
      {{ snapshot.capabilities.engine_version }}，未指定的参数将跟随当前引擎，请先核对预检结果。
    </div>
    <div class="workspace">
      <Library v-if="library" @place="place" />
      <div v-if="library || inspector" class="shade" @click="closeSides"></div>
      <main>
        <Canvas ref="board" />
        <button v-if="!library" title="打开节点库" class="hud expand-left" @click="openLibrary">
          <PanelLeft />
        </button>
        <button v-if="!inspector" title="打开参数" class="hud expand-right" @click="openInspector">
          <PanelRight />
        </button>
      </main>
      <Inspector v-if="inspector" />
    </div>
    <RunPanel />
    <footer class="bar">
      <button class="panel-toggle" :class="{ running: activeCount, open: panel }" @click="togglePanel">
        <ListVideo :size="16" />
        {{ paused ? '队列暂停' : '任务队列' }}{{ activeCount ? ' · ' + activeCount : '' }}
      </button>
      <button v-if="pending && !busy" @click="enqueue(false, true)" title="沿用原请求编号，避免重复提交">
        <RotateCw :size="14" />
        重试提交
      </button>
      <span>
        <Layers :size="14" />
        {{ doc.nodes.length }} 个节点
      </span>
      <span>{{ doc.edges.length }} 条连接</span>
      <span class="wide">
        {{
          selectionEdge
            ? '已选连接，按 Delete 移除'
            : selected.length
              ? '已选 ' + selected.length + ' 个节点'
              : '双击画布添加节点'
        }}
      </span>
      <div class="grow" />
      <span v-if="saved && !readonly" class="wide">
        <Check :size="13" />
        已保存到本机
      </span>
      <span>LP Canvas {{ version }}</span>
      <span v-if="online">引擎 {{ snapshot.capabilities.engine_version }}</span>
    </footer>
    <ServiceSettings v-if="settings" @close="settings = false" />
    <NativeImport v-if="importDialog" />
    <CheckDialog v-if="showCheck" />
    <ComparisonDialog v-if="comparisonNode" />
    <div v-if="toast" class="toast" role="status" @click="toast = ''">{{ toast }}</div>
  </div>
</template>
