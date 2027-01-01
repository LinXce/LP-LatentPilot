<script setup lang="ts">
import { tx } from './i18n/core.ts'
import { language } from './i18n/canvas.ts'
import KeyHint from './ui/KeyHint.vue'
import StatusMessages from './ui/StatusMessages.vue'
import { design, motion, theme, temporaryPreferences } from './theme'
import ComparisonDialog from './run/ComparisonDialog.vue'
import { comparisonNode } from './run/state'
import { computed, ref, watch, onMounted, defineAsyncComponent } from 'vue'
import { useWorkspace } from './ui/useWorkspace'
import { useWorkspaceKeys } from './ui/useWorkspaceKeys'
const SamplingPage = defineAsyncComponent(() => import('./run/SamplingPage.vue'))
const PromptShelf = defineAsyncComponent(() => import('./prompts/PromptShelf.vue'))
const SettingsPage = defineAsyncComponent(() => import('./ui/SettingsPage.vue'))
import { source as weightSource } from './weights/state'
const WeightDialog = defineAsyncComponent(() => import('./weights/WeightDialog.vue'))
import { rankEditor, closeRanks, applyRanks } from './ui/rankEditor'
const RankDialog = defineAsyncComponent(() => import('./ui/RankDialog.vue'))
import {
  Save,
  Undo2,
  Redo2,
  PanelLeft,
  PanelRight,
  CircleCheck,
  Play,
  ArrowLeft,
  CopyPlus,
  Layers,
  Check,
  ListVideo,
  RotateCw,
} from '@lucide/vue'
import { exportText } from './flow/editor'
import ExportDialog from './ui/ExportDialog.vue'
import RunPanel from './run/RunPanel.vue'
import DeviceMonitor from './ui/DeviceMonitor.vue'
import { panel, expanded, activeCount, paused } from './run/state'
import { pending, busy, enqueue } from './run/submission'
import QueueCue from './run/QueueCue.vue'
import ResourceLibrary from './library/ResourceLibrary.vue'
import { opened, resourcePage, pageBusy } from './library/state'
import NavRail from './ui/NavRail.vue'
import PaneDivider from './ui/PaneDivider.vue'
import { usePaneWidths } from './ui/usePaneWidths'
import WindowControls from './ui/WindowControls.vue'
import { isDesktop, monitorAppearance, monitorLanguage, drag, closePrompt, serviceClosing } from './desktop'
import { exitStage, cancelExitWait } from './exitGate'
import CloseDialog from './ui/CloseDialog.vue'
import ExitProgress from './ui/ExitProgress.vue'
import Modal from './ui/Modal.vue'
import WorkflowMenu from './ui/WorkflowMenu.vue'
import WorkflowPages from './ui/WorkflowPages.vue'
import SaveWorkflowDialogs from './ui/SaveWorkflowDialogs.vue'
import { saveWorkflow } from './library/workflowSave'
import { modified } from './flow/pages'
import { checkRestoredPages } from './flow/restoredPages'
import NativeImport from './ui/NativeImport.vue'
import CheckDialog from './ui/CheckDialog.vue'
import { preflightAndRun, runBlocked } from './ui/usePreflightSubmit'
import { draftInput } from './flow/draftInput'
import TuningDialog from './ui/TuningDialog.vue'
import { closeTuning, tuningNode } from './ui/useTuning'
import { showCheck, importDialog, canPreview, preflight } from './flow/preflight'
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
import SimpleConfig from './ui/SimpleConfig.vue'
import ParamSelect from './ui/ParamSelect.vue'
import { finishDraftInput } from './flow/draftInput'
import Library from './ui/Library.vue'
import Inspector from './ui/Inspector.vue'
import {
  doc,
  focus,
  selected,
  canUndo,
  canRedo,
  undo,
  activePage,
  library,
  inspector,
  parameterMode,
  editorView,
  saved,
  selectionEdge,
  readonly,
  inspecting,
  leaveSnapshot,
} from './flow/editor'
import { derive, creating } from './run/history'
import { online, connecting, reason, reconnect, snapshot } from './client'
const {
  settings,
  showPrompts,
  session,
  tool,
  pageTitle,
  backLabel,
  showSettings,
  showSampling,
  showModels,
  useModel,
  leaveTools,
  back,
} = useWorkspace()
const board = ref<InstanceType<typeof Canvas>>()
const resumeView = ref(false)
function openParameters(mode: 'panel' | 'simple' = 'panel') {
  finishDraftInput()
  if (!parameterMode.value) resumeView.value = true
  editorView.value = mode
}
function showCanvas() {
  if (!parameterMode.value) return
  finishDraftInput()
  editorView.value = 'canvas'
  if (innerWidth < 900) inspector.value = false
}
if (isDesktop) {
  watch(language, (value) => monitorLanguage(value, temporaryPreferences.value), { immediate: true })
  watch(
    [design, theme],
    ([style, mode]) => {
      if (!temporaryPreferences.value) monitorAppearance(style, mode)
    },
    { immediate: true },
  )
}
watch(activePage, () => {
  expanded.value = false
})
watch([activePage, readonly], closeTuning)
watch(focus, ({ fit, id }) => {
  if (id) expanded.value = false
  if (parameterMode.value && fit) resumeView.value = false
})
function hideLibrary() {
  if (innerWidth < 900) library.value = false
}
function place(k: string) {
  board.value?.place(k)
  hideLibrary()
}
onMounted(() => {
  checkRestoredPages()
  reconnect()
})
const paneStyle = usePaneWidths()
useWorkspaceKeys({ board, pageTitle, showCanvas, showSettings, back })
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
  () =>
    (paused.value ? tx('队列暂停') : tx('任务队列')) + (activeCount.value ? ' · ' + activeCount.value : ''),
)
function togglePanel() {
  panel.value = !panel.value
}
</script>
<template>
  <div class="app" :class="{ desktop: isDesktop }" :style="paneStyle">
    <NavRail
      :tool="tool"
      @settings="showSettings()"
      @canvas="showCanvas"
      @simple="openParameters('simple')"
      @sampling="showSampling()"
      @prompts="showPrompts"
      @navigate="leaveTools"
    />
    <div class="studio">
      <header class="topbar" :class="{ readonly }" @mousedown="drag">
        <template v-if="pageTitle">
          <button
            class="return-board"
            :title="backLabel"
            :aria-label="backLabel"
            :disabled="pageBusy"
            @click="back"
          >
            <ArrowLeft />
          </button>
          <strong class="page-title">{{ pageTitle }}</strong>
          <div class="grow" />
        </template>
        <template v-else>
          <WorkflowMenu v-if="!readonly" />
          <template v-if="readonly">
            <span class="wide snapshot-label">{{ tx('只读快照 · {0}', inspecting.slice(0, 7)) }}</span>
            <button class="outline" @click="leaveSnapshot">{{ tx('回到草稿') }}</button>
            <button
              :aria-label="tx('复制为新工作流')"
              :title="tx('复制为新工作流')"
              :disabled="creating || !online"
              @click="derive(inspecting)"
            >
              <CopyPlus />
              <span class="wide">{{ tx('复制为新工作流') }}</span>
            </button>
          </template>
          <template v-else>
            <button
              class="quick-save"
              :title="tx('保存当前工作流 (Ctrl S)')"
              :aria-label="tx('保存当前页签')"
              :disabled="activePage.saving"
              @click="saveWorkflow()"
            >
              <Save />
            </button>
            <i class="separator wide" />
            <button class="wide" :title="tx('撤销 (Ctrl Z)')" :disabled="!canUndo" @click="undo()">
              <Undo2 />
            </button>
            <button class="wide" :title="tx('重做 (Ctrl Y)')" :disabled="!canRedo" @click="undo(false)">
              <Redo2 />
            </button>
            <WorkflowPages />
          </template>
          <div class="grow" />
          <ParamSelect
            :disabled="readonly"
            :aria-label="tx('训练目标')"
            v-if="targets.length > 1"
            class="choose-target"
            :title="chosen?.label || tx('训练目标')"
            :value="doc.target"
            @change="selectTarget(($event.target as HTMLSelectElement).value)"
          >
            <option value="" disabled>{{ tx('选择训练任务') }}</option>
            <option v-for="(n, i) in targets" :key="n.id" :value="n.id">
              {{ n.label || tx('训练 {0}', i + 1) }}
            </option>
          </ParamSelect>
          <button
            type="button"
            v-if="!readonly"
            class="prepare-link"
            :aria-label="tx('训练准备')"
            aria-haspopup="dialog"
            :title="
              !runTarget
                ? tx('选择训练目标或从模板开始')
                : attention.length
                  ? tx('训练准备 · {0} 项待核对', attention.length)
                  : tx('训练准备 · 核对目录和常用参数')
            "
            @click="prepareOpen = true"
          >
            <ListChecks />
            <span>{{ tx('训练准备') }}</span>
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
              previewTarget
                ? canPreview
                  ? tx('预览数据集')
                  : tx('请连接支持数据预览的引擎')
                : tx('检查所选训练任务')
            "
            @click="reviewOrCheck"
          >
            <CircleCheck />
            {{ previewTarget ? tx('预览数据') : tx('预检') }}
          </button>
          <button
            v-if="!readonly && targets.length"
            type="button"
            class="check-run"
            :aria-label="tx('预检并运行')"
            :title="
              tx(
                '预检并运行 · {0}',
                runBlocked ||
                  (paused ? tx('通过后加入已暂停的队列') : tx('通过后自动将所选训练任务加入队列')),
              )
            "
            :disabled="!!runBlocked || showCheck"
            @click="$event.detail <= 1 && preflightAndRun()"
          >
            <Play fill="currentColor" aria-hidden="true" />
            <span>{{ tx('预检并运行') }}</span>
          </button>
        </template>
        <WindowControls v-if="isDesktop" />
      </header>
      <div class="editing-deck" :class="{ 'focus-run': expanded }" :inert="!!pageTitle">
        <div id="workflow-editor" class="workspace" :key="activePage.key" :inert="expanded">
          <SimpleConfig v-if="editorView === 'simple'" @full="openParameters()" @close="showCanvas" />
          <TrainingPanel v-else-if="parameterMode" @simple="openParameters('simple')" @close="showCanvas" />
          <template v-else>
            <Transition name="dismiss" :css="motion"><Library v-if="library" @place="place" /></Transition>
            <PaneDivider v-if="library" pane="library" />
            <div v-if="library || inspector" class="shade" @click="closeSides"></div>
            <main>
              <Canvas ref="board" :resume="resumeView" />
              <button
                v-if="!library"
                :title="tx('打开节点库')"
                class="hud expand-left"
                @click="openLibrary"
              >
                <PanelLeft />
              </button>
              <button
                v-if="!inspector"
                :title="tx('打开参数')"
                class="hud expand-right"
                @click="openInspector"
              >
                <PanelRight />
              </button>
            </main>
            <Transition name="dismiss" :css="motion">
              <Inspector v-if="inspector" @expand="openParameters()" />
            </Transition>
            <PaneDivider v-if="inspector" pane="inspector" />
          </template>
        </div>
        <RunPanel @trials="showSampling" />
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
            :title="tx('重试「{0}」的原提交，参数沿用提交时快照', pending.flow.name)"
          >
            <RotateCw :size="14" />
            {{ tx('重试提交') }}
          </button>
          <QueueCue v-if="!pending" />
          <template v-if="!parameterMode">
            <span class="node-count">
              <Layers :size="14" />
              {{ tx('{0} 个节点', doc.nodes.length) }}
            </span>
            <span class="edge-count">{{ tx('{0} 条连接', doc.edges.length) }}</span>
            <span class="wide selection-count">
              <template v-if="selectionEdge">
                {{ tx('已选连接，按') }}
                <KeyHint keys="Delete" />
                {{ tx('移除') }}
              </template>
              <template v-else>
                {{ selected.length ? tx('已选 {0} 个节点', selected.length) : tx('双击画布搜索节点') }}
              </template>
            </span>
          </template>
          <StatusMessages
            v-if="!pageTitle"
            :key="activePage.key"
            :source="doc.engine"
            :readonly="readonly"
            :has-target="!!chosen"
            @review="preflight('train', doc.target, 'review')"
          />
          <span v-if="draftInput && !readonly" class="wide save-state">{{ tx('正在编辑…') }}</span>
          <span v-else-if="saved && !readonly" class="wide save-state">
            <Check :size="13" />
            {{
              activePage.saving
                ? tx('正在保存…')
                : activePage.binding && !modified(activePage)
                  ? tx('已保存到工作流库')
                  : tx('草稿已缓存')
            }}
          </span>
          <DeviceMonitor v-if="!pageTitle" />
          <button
            class="connection"
            :aria-label="connecting ? tx('连接中') : online ? tx('引擎已连接') : tx('离线编辑')"
            :title="tx(reason) || tx('本机资源与服务')"
            @click="showSettings('service')"
          >
            <i :class="{ lit: online }" />
            <span>{{ connecting ? tx('连接中') : online ? tx('引擎已连接') : tx('离线编辑') }}</span>
          </button>
        </footer>
      </div>
      <SettingsPage v-if="settings" :initial="settings" @close="back" />
      <SamplingPage v-else-if="tool === 'sampling'" :session="session" @back="back" @models="showModels" />
      <PromptShelf v-else-if="tool === 'prompts'" inline @close="back" />
      <ResourceLibrary
        v-if="opened && !readonly && !(tool && resourcePage)"
        :key="resourcePage ?? 'popup'"
        @sample="useModel"
      />
      <footer v-if="pageTitle" class="bar resource-feedback">
        <StatusMessages />
      </footer>
    </div>
    <SaveWorkflowDialogs />
    <WeightDialog v-if="weightSource" :source="weightSource" @close="weightSource = undefined" />
    <ExportDialog v-if="exportText" />
    <NativeImport v-if="importDialog" />
    <StartWorkflow v-if="startOpen && !readonly" @opened="leaveTools" />
    <RankDialog v-if="rankEditor" v-bind="rankEditor" @close="closeRanks" @apply="applyRanks" />
    <PrepareDialog v-if="prepareOpen && !readonly" @service="showSettings('service')" />
    <CheckDialog v-if="showCheck" />
    <TuningDialog v-if="tuningNode" :node="tuningNode" @close="closeTuning" />
    <ComparisonDialog v-if="comparisonNode" />
    <ExitProgress v-if="serviceClosing" :busy="serviceClosing === 'busy'" />
    <CloseDialog v-else-if="closePrompt" :key="closePrompt.id" :prompt="closePrompt" />
    <Modal
      v-else-if="exitStage === 'waiting'"
      class="exit-wait"
      :title="tx('退出应用')"
      hide-minimize
      @close="cancelExitWait"
    >
      <p role="status">{{ tx('正在等待当前操作完成，随后会重新核对训练队列。') }}</p>
      <template #footer>
        <button class="outline" autofocus @click="cancelExitWait">{{ tx('取消退出') }}</button>
      </template>
    </Modal>
  </div>
</template>
