<script setup lang="ts">
import { onMounted, onBeforeUnmount, shallowRef, computed } from 'vue'
import {
  Pause,
  Play,
  ChevronLeft,
  ChevronRight,
  Square,
  X,
  ChevronDown,
  RefreshCw,
  Gauge,
} from '@lucide/vue'
import {
  doc,
  inspecting,
  readonly,
  canUndo,
  canRedo,
  saveBeforeNavigation,
  saveBeforeClose,
  saveToTray,
  restoredSession,
} from '../flow/editor'
import { motion } from '../theme'
import { pageBusy } from '../library/state'
import { forgetParkedHistory } from '../flow/trayHistory'
import { connectDesktop, showLightMonitor } from '../desktop'
import { inspectRun, loadingGraph } from './history'
import { display } from '../flow/labels'
import Modal from '../ui/Modal.vue'
import { online, snapshot, notify } from '../client'
import {
  monitor,
  pause,
  panel,
  pending,
  paused,
  page,
  total,
  runs,
  refresh,
  observe,
  target,
  tab,
  lost,
  control,
  actionPending,
  busy,
  setPage,
} from './state'
import { type Run, statuses, stageText, percent } from './protocol'
import History from './History.vue'
import Gallery from './Gallery.vue'
import Artifacts from './Artifacts.vue'
import { keepObservations } from './observers'
import { followAssets } from './assets'
import Metrics from './Metrics.vue'
import LogList from './LogList.vue'
followAssets()
keepObservations()
let stop: () => void
let disconnect: (() => void) | undefined
onMounted(() => {
  if (restoredSession) {
    panel.value = restoredSession.panel
    if (tabs.includes(restoredSession.tab)) tab.value = restoredSession.tab
  }
  stop = monitor()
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
    () => {
      if (!busy.value && !actionPending.value && !pageBusy.value) return false
      notify('操作正在提交，请稍后再关闭窗口')
      return true
    },
  )
})
onBeforeUnmount(() => {
  stop?.()
  disconnect?.()
})
const confirming = shallowRef<Run>()
const switching = shallowRef(false)
function openMonitor() {
  if (!switching.value && (canUndo.value || canRedo.value)) {
    switching.value = true
    return
  }
  switching.value = false
  if (saveBeforeNavigation()) showLightMonitor()
}
const action = computed(() => (confirming.value?.status === 'queued' ? 'cancel' : 'stop'))
const anotherBranch = computed(
  () =>
    target.value &&
    (target.value.workflow !== doc.value.id ||
      target.value.target !== doc.value.target ||
      Boolean(inspecting.value && inspecting.value !== target.value.id)),
)
const tabs = ['指标', '日志', '样图', '产物', '快照']
async function accept() {
  if (confirming.value) await control(confirming.value, action.value)
  confirming.value = undefined
}
</script>
<template>
  <Transition name="dismiss" :css="motion">
    <section v-if="panel" class="run-panel" aria-label="训练监视器">
      <div class="queue-head">
        <strong>任务队列</strong>
        <small>{{ total }}</small>
        <div class="grow" />
        <button
          :disabled="actionPending || !online || lost"
          :title="paused ? '继续出队' : '暂停出队，不影响当前训练'"
          @click="$event.detail <= 1 && pause()"
          @keydown="$event.repeat && ['Enter', ' '].includes($event.key) && $event.preventDefault()"
        >
          <component :is="paused ? Play : Pause" :size="14" />
          {{ paused ? '继续' : '暂停' }}
        </button>
        <button title="刷新任务" @click="refresh(true)"><RefreshCw :size="14" /></button>
      </div>
      <div class="queue-body">
        <div class="scroll">
          <button
            v-for="r in runs"
            :key="r.id"
            class="job"
            :data-run="r.id"
            :class="{ chosen: r.id === target?.id }"
            @click="observe(r.id)"
          >
            <div>
              <b>{{ r.name }}</b>
              <small :class="r.status">{{ statuses[r.status] }}</small>
            </div>
            <div>
              <small>{{ display(r.adapter) }} · {{ r.id.slice(0, 7) }}</small>
              <small>
                {{
                  new Date(r.created * 1000).toLocaleString('zh-CN', {
                    month: 'numeric',
                    day: 'numeric',
                    hour: '2-digit',
                    minute: '2-digit',
                    hour12: false,
                  })
                }}
              </small>
            </div>
          </button>
          <p v-if="!runs.length" class="tip">暂无任务</p>
        </div>
        <div v-if="total > 25" class="flex-row pager">
          <button title="上一页" :disabled="!page" @click="setPage(page - 25)">
            <ChevronLeft :size="15" />
          </button>
          <small>{{ 1 + page / 25 }} / {{ Math.ceil(total / 25) }}</small>
          <button title="下一页" :disabled="page + 25 >= total" @click="setPage(page + 25)">
            <ChevronRight :size="15" />
          </button>
        </div>
      </div>
      <div class="run-head">
        <div class="tabs">
          <button v-for="t in tabs" :key="t" :class="{ selected: tab === t }" @click="tab = t">
            {{ t }}
          </button>
        </div>
        <div class="grow" />
        <span v-if="lost || !online" class="warning">连接中断，正在重试</span>
        <button
          v-if="target && ['queued', 'starting', 'running'].includes(target.status)"
          class="danger"
          :disabled="actionPending || !online || lost"
          @click="confirming = target"
        >
          <component :is="target.status === 'queued' ? X : Square" :size="13" />
          {{ target.status === 'queued' ? '取消排队' : '正常停止' }}
        </button>
        <button
          v-if="online && !readonly && snapshot.capabilities.features.includes('monitor')"
          class="light-monitor"
          :disabled="busy || actionPending || loadingGraph || lost"
          aria-label="轻量监视"
          title="轻量监视 · 释放画布，只显示训练摘要，返回可继续编辑"
          @click="openMonitor"
        >
          <Gauge :size="15" />
          <span>轻量监视</span>
        </button>
        <button title="收起监视器" @click="panel = false"><ChevronDown :size="17" /></button>
      </div>
      <div class="run-body" v-if="target" :data-status="target.status" :data-current="target.id">
        <div class="run-meta">
          <b>{{ target.name }}</b>
          <small>
            {{ display(target.base_model) }} · {{ display(target.adapter) }} · {{ display(target.device) }}
          </small>
          <small v-if="anotherBranch" class="warning">正在查看其他分支</small>
          <button
            v-if="snapshot.capabilities.features.includes('history') && inspecting !== target.id"
            class="inspect-run"
            :disabled="loadingGraph || !online"
            title="查看提交时的只读画布，保留当前草稿和监视器"
            @click="inspectRun(target.id)"
          >
            {{ loadingGraph ? '正在读取…' : '查看运行画布' }}
          </button>
          <small v-else-if="inspecting === target.id">当前运行快照</small>
          <div class="grow" />
          <span :class="target.status">{{ stageText(target) }}</span>
        </div>
        <div class="run-meter"><i :style="{ width: percent(target) + '%' }"></i></div>
        <Metrics v-if="tab === '指标'" :run="target" />
        <LogList v-else-if="tab === '日志'" />
        <Gallery v-else-if="tab === '样图'" />
        <Artifacts v-else-if="tab === '产物'" />
        <History v-else />
      </div>
      <div v-else class="tip">在画布上选择训练目标，通过预检后即可排队。</div>
      <Modal v-if="switching" title="切换到轻量监视" @close="switching = false">
        <p>训练会继续，画布草稿将保存在本机。返回时可以接着编辑，本次撤销和重做记录会清空。</p>
        <template #footer>
          <button @click="switching = false">留在画布</button>
          <button class="primary" @click="openMonitor">保存草稿并切换</button>
        </template>
      </Modal>
      <Modal
        v-if="confirming"
        :title="action === 'cancel' ? '取消排队' : '请求正常停止'"
        @close="confirming = undefined"
      >
        <p>{{ confirming.name }} · {{ confirming.id.slice(0, 7) }}</p>
        <p>
          {{
            action === 'cancel'
              ? '仅取消尚未启动的本次任务。若已启动，需要重新确认停止。'
              : '引擎将在安全边界停止，尽量保存已完成的更新。首次更新前停止不会生成保存点。其他任务仍将按队列执行。'
          }}
        </p>
        <template #footer>
          <button @click="confirming = undefined">返回</button>
          <button class="danger" :disabled="actionPending" @click="accept">
            {{ action === 'cancel' ? '确认取消排队' : '确认停止训练' }}
          </button>
        </template>
      </Modal>
    </section>
  </Transition>
</template>
