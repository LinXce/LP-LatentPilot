<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { onMounted, onBeforeUnmount, shallowRef, computed, defineAsyncComponent, watch } from 'vue'
import {
  Pause,
  Play,
  Square,
  X,
  ChevronDown,
  RefreshCw,
  Gauge,
  Maximize2,
  Minimize2,
  ListChecks,
  SlidersHorizontal,
  Images,
} from '@lucide/vue'
import { isTrialWeight } from './trialPlan'
import {
  current,
  doc,
  inspector,
  inspecting,
  leaveSnapshot,
  readonly,
  pages,
  saveBeforeNavigation,
  saveBeforeClose,
  saveToTray,
  restoredSession,
} from '../flow/editor'
import { motion } from '../theme'
import { prepareOpen } from '../ui/setup'
import { locating } from './locate'
import { pageBusy } from '../library/state'
import { forgetParkedHistory } from '../flow/trayHistory'
import { connectDesktop, showLightMonitor } from '../desktop'
import { lockedDialogs } from '../exitGate'
import { inspectRun, loadingGraph } from './history'
import Modal from '../ui/Modal.vue'
import ControlDialog from './ControlDialog.vue'
import LiveDialog from './LiveDialog.vue'
import { online, snapshot, notify } from '../client'
import {
  activeCount,
  editorVisible,
  expanded,
  panel,
  paused,
  total,
  runs,
  target,
  tab,
  lost,
  actionPending,
} from './state'
import { monitor, pause, refresh, forgetDeleted } from './monitor'
import { pending, busy } from './submission'
import { type Run, stageText, percent, finished } from './protocol'
import History from './History.vue'
import Gallery from './Gallery.vue'
import Artifacts from './Artifacts.vue'
import RunMeta, { forgetNotes } from './RunMeta.vue'
import { isObserver, keepObservations, forgetObservations } from './observers'
import { oneRecord, type HistoryRemoval } from './historyDeletion'
import DeleteHistoryDialog from './DeleteHistoryDialog.vue'
import { followAssets, data as results, error as artifactError } from './assets'
import RunList from './RunList.vue'
import type { Experiment } from './experiments'
import Metrics from './Metrics.vue'
import LogList from './LogList.vue'
import ResizeGrip from '../ui/ResizeGrip.vue'
import { useMonitorHeight } from './monitorHeight'
const monitorPanel = shallowRef<HTMLElement>()
const emit = defineEmits<{ trials: [run: Run] }>()
const trialSource = computed(() => {
  const run = target.value,
    files = results.value?.exports
  if (
    !run ||
    !finished(run.status) ||
    !files ||
    !snapshot.value.capabilities.features.includes('weight_trials') ||
    !files.some(isTrialWeight)
  )
    return
  return run
})
const {
  drag,
  save: saveHeight,
  min,
  max,
  value: height,
  style: heightStyle,
} = useMonitorHeight(monitorPanel)
followAssets()
keepObservations()
let stop: () => void
let disconnect: (() => void) | undefined
onMounted(() => {
  if (restoredSession) {
    panel.value = restoredSession.panel
    if (tabs.includes(restoredSession.tab)) tab.value = restoredSession.tab
  }
  stop = monitor({
    workflowId: () => doc.value.id,
    hasObservers: () => doc.value.nodes.some(isObserver),
    showLabels: () => inspector.value && !readonly.value && current.value?.kind === 'train',
  })
  disconnect = connectDesktop(
    saveBeforeClose,
    () => {
      // A second EXE can request the monitor before the first catalog fetch.
      // The launcher has independently verified the service for this request.
      if (
        readonly.value ||
        busy.value ||
        actionPending.value ||
        loadingGraph.value ||
        switching.value ||
        document.querySelector('dialog[open]') ||
        (online.value && !snapshot.value.capabilities.features.includes('monitor'))
      )
        return
      panel.value = true
      openMonitor()
    },
    () =>
      !busy.value &&
      !actionPending.value &&
      !loadingGraph.value &&
      !pending.value &&
      !pageBusy.value &&
      !switching.value &&
      !document.querySelector('dialog[open]') &&
      saveToTray(panel.value, tab.value),
    forgetParkedHistory,
    (legacy) => {
      if (
        !busy.value &&
        !actionPending.value &&
        !pageBusy.value &&
        !pages.value.some((page) => page.saving) &&
        !lockedDialogs.value
      )
        return false
      if (legacy) notify(tx('操作正在提交，请稍后再关闭窗口'))
      return true
    },
  )
})
onBeforeUnmount(() => {
  stop?.()
  disconnect?.()
})
const confirming = shallowRef<Run>()
const removal = shallowRef<HistoryRemoval>()
function removed(keys: string[], revision: number) {
  const ids = new Set(keys)
  removal.value = undefined
  if (ids.has(inspecting.value)) leaveSnapshot()
  if (baseline.value && ids.has(baseline.value.row.id)) baseline.value = undefined
  forgetObservations(ids)
  forgetNotes(ids)
  forgetDeleted(ids, revision)
}
const controlling = shallowRef<string>()
const RecoveryDialog = defineAsyncComponent(() => import('./RecoveryDialog.vue'))
const AnalysisPane = defineAsyncComponent(() => import('./AnalysisPane.vue'))
const recovery = shallowRef('')
// This component outlives its panel. Never reopen a dismissed task dialog when the panel returns.
watch(
  () => panel.value && target.value?.id,
  (id) => {
    if (id !== recovery.value) recovery.value = ''
    if (!id) {
      if (!panel.value) removal.value = undefined
      controlling.value = undefined
      confirming.value = undefined
      switching.value = false
    }
  },
)
const needsRecovery = computed(() => {
  const s = target.value?.status
  return (
    s &&
    finished(s) &&
    s !== 'canceled' &&
    snapshot.value.capabilities.features.includes('recovery') &&
    (s !== 'succeeded' ||
      artifactError.value ||
      results.value?.issues?.length ||
      results.value?.metrics?.sample_errors)
  )
})
const switching = shallowRef(false)
function openMonitor() {
  if (!switching.value && pages.value.some((p) => p.undo.length || p.redo.length)) {
    switching.value = true
    return
  }
  switching.value = false
  if (saveBeforeNavigation()) showLightMonitor()
}
const mismatch = computed(() => {
  const row = target.value
  if (!row) return ''
  if (row.workflow !== doc.value.id) return tx('其他工作流')
  if (row.target !== doc.value.target) return tx('其他训练分支')
  if (inspecting.value && inspecting.value !== row.id) return tx('其他运行记录')
  return ''
})
function prepare() {
  panel.value = false
  prepareOpen.value = true
}
function inspect() {
  if (!target.value) return
  expanded.value = false
  void inspectRun(target.value.id)
}
const RunCompare = defineAsyncComponent(() => import('./RunCompare.vue'))
const baseline = shallowRef<Experiment>()
watch([panel, tab], ([shown, active]) => {
  if (!shown || active !== '对比') baseline.value = undefined
})
const tabs = ['指标', '性能', '日志', '样图', '产物', '快照', '对比']
</script>
<template>
  <Transition name="dismiss" :css="motion">
    <section
      v-if="panel && editorVisible"
      ref="monitorPanel"
      class="run-panel"
      :aria-label="tx('训练监视器')"
      :style="heightStyle"
    >
      <ResizeGrip
        v-if="!expanded && max > min"
        side="top"
        :label="tx('调整训练监视器高度')"
        :min="min"
        :max="max"
        :value="height"
        @preview="drag = $event"
        @change="saveHeight"
        @reset="saveHeight(0)"
      />
      <div class="queue-head">
        <strong>{{ tx('任务队列') }}</strong>
        <small :title="tx('未完成 {0} 项，共 {1} 项', activeCount, total)">{{ total }}</small>
        <div class="grow" />
        <button
          :disabled="actionPending || !online || lost"
          :title="paused ? tx('继续出队') : tx('暂停出队，不影响当前训练')"
          @click="$event.detail <= 1 && pause()"
          @keydown="$event.repeat && ['Enter', ' '].includes($event.key) && $event.preventDefault()"
        >
          <component :is="paused ? Play : Pause" :size="14" />
          {{ paused ? tx('继续') : tx('暂停') }}
        </button>
        <button :title="tx('刷新任务')" @click="refresh(true)"><RefreshCw :size="14" /></button>
      </div>
      <RunList @remove="removal = $event" />
      <div class="run-head">
        <div class="tabs">
          <button
            v-for="t in tabs"
            :key="t"
            :class="{ selected: tab === t }"
            :title="t === '快照' ? tx('复用部分参数、查看与导出训练工作流') : undefined"
            @click="tab = t"
          >
            {{ tx(t) }}
          </button>
        </div>
        <div class="grow" />
        <span v-if="lost || !online" class="warning">{{ tx('连接中断，正在重试') }}</span>
        <button
          v-if="trialSource"
          class="outline trial-action"
          :aria-label="tx('权重对比 · 当前任务')"
          :title="tx('在生图采样中对比本任务的导出权重')"
          :disabled="lost || !online"
          @click="emit('trials', trialSource)"
        >
          <Images :size="15" />
          <span>{{ tx('权重对比') }}</span>
        </button>
        <button
          v-if="target && needsRecovery"
          class="outline"
          :disabled="lost || !online"
          @click="recovery = target.id"
        >
          <ListChecks :size="14" />
          {{ tx('恢复建议') }}
        </button>
        <button
          v-if="
            target?.status === 'running' &&
            target.stage === 'train' &&
            snapshot.capabilities.features.includes('live_controls') &&
            target.engine === snapshot.capabilities.engine_version
          "
          class="outline live-button"
          :disabled="actionPending || !online || lost"
          @click="controlling = target.id"
        >
          <SlidersHorizontal :size="14" />
          {{ target.live?.paused ? tx('训练已暂停') : tx('训练控制') }}
        </button>
        <button
          v-if="target && ['queued', 'starting', 'running'].includes(target.status)"
          class="danger"
          :disabled="actionPending || !online || lost"
          @click="confirming = target"
        >
          <component :is="target.status === 'queued' ? X : Square" :size="13" />
          {{ target.status === 'queued' ? tx('取消排队') : tx('正常停止') }}
        </button>
        <button
          v-if="online && !readonly && snapshot.capabilities.features.includes('monitor')"
          class="light-monitor"
          :disabled="busy || actionPending || loadingGraph || lost"
          :aria-label="tx('轻量监视')"
          :title="tx('轻量监视 · 释放画布，只显示训练摘要，返回可继续编辑')"
          @click="openMonitor"
        >
          <Gauge :size="15" />
          <span>{{ tx('轻量监视') }}</span>
        </button>
        <button
          class="resize-monitor"
          :aria-pressed="expanded"
          :aria-label="expanded ? tx('还原监视器') : tx('展开监视器')"
          :title="expanded ? tx('还原监视器 · Esc') : tx('展开监视器')"
          @click="expanded = !expanded"
        >
          <component :is="expanded ? Minimize2 : Maximize2" :size="15" />
        </button>
        <button :title="tx('收起监视器')" @click="panel = false"><ChevronDown :size="17" /></button>
      </div>
      <div class="run-body" v-if="target" :data-status="target.status" :data-current="target.id">
        <RunMeta
          :key="target.id"
          :run="target"
          :mismatch="mismatch"
          @inspect="inspect"
          @remove="removal = oneRecord($event)"
        />
        <div
          class="run-meter"
          role="progressbar"
          :aria-label="tx('训练更新进度')"
          :aria-valuenow="Math.floor(percent(target))"
          :aria-valuetext="stageText(target) + ' · ' + Math.floor(percent(target)) + '%'"
        >
          <i :style="{ width: percent(target) + '%' }"></i>
        </div>
        <Metrics v-if="tab === '指标'" :run="target" />
        <AnalysisPane v-else-if="tab === '性能'" :key="target.id" :run="target" />
        <LogList v-else-if="tab === '日志'" :key="target.id" />
        <Gallery v-else-if="tab === '样图'" />
        <Artifacts v-else-if="tab === '产物'" :key="target.id" />
        <RunCompare v-else-if="tab === '对比'" :key="target.id" :run="target" v-model:baseline="baseline" />
        <History v-else />
      </div>
      <div v-else class="tip empty-queue">
        <template v-if="lost || !online">
          {{ tx('连接恢复后会重新读取队列，已提交的任务由本机引擎管理。') }}
        </template>
        <template v-else-if="runs.length || locating">{{ tx('正在读取任务…') }}</template>
        <template v-else>
          <span>{{ tx('从当前画布核对模型、数据和输出，预检通过后再排队。') }}</span>
          <button v-if="!readonly" class="outline" @click="prepare">
            <ListChecks :size="15" />
            {{ tx('打开训练准备') }}
          </button>
        </template>
      </div>
      <DeleteHistoryDialog
        v-if="removal"
        :request="removal"
        @close="removal = undefined"
        @removed="removed"
      />
      <Modal v-if="switching" :title="tx('切换到轻量监视')" @close="switching = false">
        <p>
          {{
            tx('训练会继续，所有页签的草稿将缓存在本机。返回时可以接着编辑，各页签的撤销和重做记录会清空。')
          }}
        </p>
        <template #footer>
          <button @click="switching = false">{{ tx('留在画布') }}</button>
          <button class="primary" @click="openMonitor">{{ tx('保存草稿并切换') }}</button>
        </template>
      </Modal>
      <ControlDialog v-if="confirming" :requested="confirming" @close="confirming = undefined" />
      <LiveDialog v-if="controlling" :run-id="controlling" @close="controlling = undefined" />
      <RecoveryDialog
        v-if="target && recovery === target.id"
        :key="target.id"
        :run="target"
        @close="recovery = ''"
      />
    </section>
  </Transition>
</template>
