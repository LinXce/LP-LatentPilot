<script setup lang="ts">
import { stepRange, windowAt } from '../flow/dataTimeline'
import { tx } from '../i18n/core.ts'
import { computed, ref, watch } from 'vue'
import { ChevronLeft, ChevronRight, Logs, X } from '@lucide/vue'
import { snapshot } from '../client'
import { points } from './state'
import { duration, type Run } from './protocol'
import { remainingSeconds } from './readouts'
import { categories, groupMarkers, type Category } from './curveEvents'
import { locateEvent, takeJump, useEventHistory } from './eventHistory'
import { metricLabels, type Metric } from './curves'
import SparkChart from './SparkChart.vue'
const props = defineProps<{ run: Run }>()
const remaining = computed(() => remainingSeconds(props.run))
const jump = takeJump(props.run.id)
const metric = ref<Metric>(jump?.metric ?? 'loss')
const chart = ref<InstanceType<typeof SparkChart>>()
const metrics = computed(() =>
  metricLabels(props.run.progress?.slider_mode, points.value, chart.value?.priorMetrics ?? []),
)
watch(metrics, (labels) => {
  if (!labels[metric.value]) metric.value = 'loss'
})
const residual = computed(() =>
  metric.value.startsWith('moss_residual_')
    ? (points.value.findLast((p) => p.moss_residual_layer != null) ??
      chart.value?.priorMetrics.findLast((p) => p.moss_residual_layer != null))
    : undefined,
)
const enabled = computed(() => snapshot.value.capabilities.features.includes('curve_events'))
const { events, loading, failed, retry } = useEventHistory(
  () => props.run.id,
  () => enabled.value,
)
const hidden = ref(new Set<Category>())
const groups = computed(() => groupMarkers(events.value, hidden.value))
const kinds = computed(() => {
  const seen = new Set(events.value.map((e) => e.category))
  return (Object.keys(categories) as Category[]).filter((k) => seen.has(k))
})
const focus = ref(jump?.step)
const index = computed(() =>
  focus.value == null ? -1 : groups.value.findIndex((g) => g.step === focus.value),
)
const selected = computed(() => groups.value[index.value])
const detail = ref<HTMLElement>()
// In the short monitor the plot may be below the fold after leaving the log.
if (jump) watch(detail, (el) => el?.scrollIntoView({ block: 'start' }), { once: true, flush: 'post' })
function toggle(k: Category) {
  if (hidden.value.has(k)) hidden.value.delete(k)
  else hidden.value.add(k)
  if (!selected.value) focus.value = undefined
}
const activeWindow = computed(() => windowAt(props.run.plan, props.run.progress?.step ?? 1))
</script>
<template>
  <div class="curve-options flex-row">
    <select v-model="metric" :aria-label="tx('曲线指标')">
      <option v-for="(label, key) in metrics" :key="key" :value="key">{{ label }}</option>
    </select>
    <small v-if="residual">
      {{
        tx('最近诊断 · 第 {0} 层 · 通道 {1}', residual.moss_residual_layer, residual.moss_residual_channel)
      }}
    </small>
    <small v-if="run.plan.pending">{{ tx('模型补齐后计算批次和步数') }}</small>
    <small v-else-if="activeWindow">
      {{ tx('数据集阶段') + ' · ' + stepRange(activeWindow.start, activeWindow.end) }}
    </small>
    <small v-else-if="run.plan.steps_per_epoch != null">
      {{ tx('{0} 步 / 轮', run.plan.steps_per_epoch) }}
    </small>
    <small v-if="remaining != null && remaining > 0" class="remaining">
      {{ tx('预计剩余 {0}', duration(remaining)) }}
    </small>
    <small v-if="run.result?.metrics?.peak_allocated_mib">
      {{ tx('峰值显存 {0} GiB', (run.result.metrics.peak_allocated_mib / 1024).toFixed(2)) }}
    </small>
    <div v-if="kinds.length" class="filters" role="group" :aria-label="tx('曲线事件筛选')">
      <span>{{ tx('事件') }}</span>
      <button
        v-for="kind in kinds"
        :key="kind"
        :aria-pressed="!hidden.has(kind)"
        @click="toggle(kind)"
        :title="tx('{0}事件', (hidden.has(kind) ? tx('显示') : tx('隐藏')) + categories[kind].label)"
      >
        <i :style="{ background: categories[kind].color }"></i>
        {{ categories[kind].label }}
      </button>
    </div>
    <small v-if="loading">{{ tx('正在读取事件…') }}</small>
    <button v-else-if="failed" @click="retry">{{ tx('部分事件未加载 · 重试') }}</button>
    <small v-else-if="!enabled && run.seq > 120">{{ tx('旧引擎仅显示最近日志中的事件') }}</small>
  </div>
  <div v-if="selected" ref="detail" class="event-detail" role="group" :aria-label="tx('已选曲线事件')">
    <button :disabled="!index" :aria-label="tx('上一个事件步')" @click="focus = groups[index - 1].step">
      <ChevronLeft :size="14" />
    </button>
    <strong>{{ tx('第 {0} 步', selected.step) }}</strong>
    <button
      :disabled="index === groups.length - 1"
      :aria-label="tx('下一个事件步')"
      @click="focus = groups[index + 1].step"
    >
      <ChevronRight :size="14" />
    </button>
    <button
      v-for="e in selected.items"
      :key="e.seq"
      class="event-log"
      @click="locateEvent('日志', e, metric)"
      :title="tx('定位日志第 {0} 条', e.seq)"
    >
      <Logs :size="13" />
      {{ e.label }} · #{{ e.seq }}
    </button>
    <button :aria-label="tx('取消事件定位')" @click="focus = undefined"><X :size="14" /></button>
  </div>
  <SparkChart
    ref="chart"
    :run="run.id"
    :points="points"
    :metric="metric"
    :metric-label="metrics[metric]"
    :events="groups"
    :event-step="selected?.step"
    @pick-event="focus = focus === $event ? undefined : $event"
  />
</template>
<style scoped>
.curve-options,
.filters,
.event-detail {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 5px 8px;
  font-size: 12px;
}
.curve-options select {
  padding: 4px 8px;
  font-size: 12px;
}
.curve-options small {
  font-size: 12px;
}
.filters {
  margin-inline-start: auto;
  gap: 4px;
}
.filters button,
.event-detail button {
  font-size: 12px;
  padding: 3px 5px;
  gap: 5px;
}
.filters button i {
  width: 7px;
  height: 7px;
  border-radius: 50%;
}
.filters button[aria-pressed='true'] {
  background: var(--panel);
  color: var(--fg);
  border: 1px solid var(--line);
}
.filters button[aria-pressed='false'] {
  text-decoration: line-through;
  opacity: 0.68;
  border: 1px dashed var(--line);
}
.event-detail {
  border-left: 3px solid var(--a);
  padding: 3px 6px;
  background: var(--panel);
  color: var(--fg);
}
.event-detail button:last-child {
  margin-left: auto;
}
.event-detail .event-log {
  color: var(--a);
  white-space: normal;
  text-align: left;
  overflow-wrap: anywhere;
}
</style>
