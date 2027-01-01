<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Minus, Plus, Maximize, SkipForward } from '@lucide/vue'
import type { Progress } from './protocol'
import {
  width,
  height,
  margin,
  metrics,
  project,
  extent,
  windowAt,
  zoomAt,
  type Metric,
  type Interval,
} from './curves'
import { useCurveHistory } from './curveHistory'
const props = withDefaults(
  defineProps<{
    points: Progress[]
    overlay?: Progress[]
    small?: boolean
    metric?: Metric
    run?: string
    otherRun?: string
  }>(),
  { metric: 'loss' },
)
const x = ref<number>()
const empty: Progress[] = []
const primary = useCurveHistory(
  () => props.run,
  () => props.points,
  () => props.metric,
)
const secondary = useCurveHistory(
  () => props.otherRun,
  () => props.overlay ?? empty,
  () => props.metric,
)
const loading = computed(() => primary.loading.value || secondary.loading.value)
const failed = computed(() => primary.failed.value || secondary.failed.value)
function retryHistory() {
  if (primary.failed.value) primary.retry()
  if (secondary.failed.value) secondary.retry()
}
const readings = computed(() => {
  const list = [primary.readings.value]
  if (props.overlay) list.push(secondary.readings.value)
  return list
})
const range = computed(() => extent(readings.value))
const zoom = ref<Interval>()
const pinned = ref(false)
const view = computed(() => {
  const full = range.value
  const part = zoom.value
  if (!part || !full) return full
  const length = part.end - part.start
  return windowAt(full, pinned.value ? full.end - length : part.start, length)
})
const span = computed(() => (view.value ? view.value.end - view.value.start : 0))
const chart = computed(() => project(readings.value, view.value))
const selected = computed(() =>
  x.value == null ? [] : (chart.value?.lines.map((l) => l.at(x.value!)) ?? []),
)
const gesture = ref<{ id: number; x: number; start: number; width: number }>()
function fit() {
  x.value = undefined
  pinned.value = false
  gesture.value = undefined
  zoom.value = undefined
}
watch(() => [props.run, props.otherRun, props.metric], fit)
function apply(next: Interval) {
  const full = range.value!
  zoom.value = next.start === full.start && next.end === full.end ? undefined : next
  pinned.value = !!zoom.value && next.end === full.end
  x.value = undefined
}
function scale(factor: number, anchor = 0.5) {
  if (range.value && view.value) apply(zoomAt(range.value, view.value, factor, anchor))
}
function pan(left: number) {
  if (range.value) apply(windowAt(range.value, left, span.value))
}
function wheel(e: WheelEvent) {
  if (props.small || !view.value || e.ctrlKey || e.metaKey) return
  const rect = (e.currentTarget as SVGElement).getBoundingClientRect()
  if (!rect.width) return
  if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
    if (!zoom.value) return
    const delta = e.deltaX || e.deltaY
    pan(view.value.start + Math.sign(delta) * Math.max(1, (span.value * Math.abs(delta)) / rect.width))
  } else {
    if (!e.deltaY || (e.deltaY > 0 && !zoom.value) || (e.deltaY < 0 && span.value <= 1)) return
    const anchor = Math.min(
      1,
      Math.max(0, (((e.clientX - rect.left) / rect.width) * width - margin) / (width - 2 * margin)),
    )
    scale(e.deltaY < 0 ? 0.75 : 4 / 3, anchor)
  }
  e.preventDefault()
}
function start(e: PointerEvent) {
  if (!zoom.value || !view.value || !e.isPrimary || e.button !== 0) return
  const el = e.currentTarget as SVGElement
  el.setPointerCapture(e.pointerId)
  gesture.value = {
    id: e.pointerId,
    x: e.clientX,
    start: view.value.start,
    width: el.getBoundingClientRect().width,
  }
  x.value = undefined
}
function cursor(e: PointerEvent) {
  const drag = gesture.value
  if (drag && drag.id === e.pointerId) {
    pan(drag.start + ((drag.x - e.clientX) * span.value) / drag.width)
    return
  }
  const box = (e.currentTarget as SVGElement).getBoundingClientRect()
  if (box.width) x.value = ((e.clientX - box.left) * width) / box.width
}
</script>
<template>
  <div class="spark" :class="{ small, zoomed: zoom, panning: gesture }" @pointerleave="x = undefined">
    <template v-if="view">
      <svg
        :viewBox="'0 0 ' + width + ' ' + height"
        preserveAspectRatio="none"
        :aria-label="metrics[metric]"
        @wheel="wheel"
        @pointerdown="start"
        @lostpointercapture="gesture = undefined"
        @dblclick="fit"
        @pointermove="!small && cursor($event)"
      >
        <g v-if="!small" stroke="#879aba30" stroke-width="1" stroke-dasharray="4 5">
          <line
            v-for="i in 3"
            :key="i"
            :x1="margin"
            :x2="width - margin"
            :y1="(height * i) / 4"
            :y2="(height * i) / 4"
          />
        </g>
        <g v-for="(line, i) in chart?.lines" :key="i" :class="{ second: i === 1 }">
          <polyline
            v-if="line.points.length"
            :points="line.d"
            fill="none"
            stroke="currentColor"
            stroke-width="1.65"
            :stroke-dasharray="i === 1 ? '7 3' : undefined"
            stroke-linejoin="round"
            vector-effect="non-scaling-stroke"
          />
          <template v-if="line.points.length <= 30 && (!small || line.points.length === 1)">
            <circle
              v-for="point in line.points"
              :key="point.step"
              :cx="point.x"
              :cy="point.y"
              :r="line.points.length === 1 ? 3.2 : 2"
              fill="currentColor"
            />
          </template>
          <line
            v-if="selected[i]"
            :x1="selected[i]!.x"
            :x2="selected[i]!.x"
            y1="0"
            :y2="height"
            stroke="currentColor"
          />
        </g>
      </svg>
      <span v-if="!small && !chart" class="empty-window">此区间没有记录该指标</span>
      <div v-if="!small && chart" class="range">
        <span>{{ chart.max.toPrecision(4) }}</span>
        <span>{{ chart.min.toPrecision(4) }}</span>
      </div>
      <div v-if="!small" class="steps">
        <span>步 {{ view.start }}</span>
        <span>{{ view.end }}</span>
      </div>
      <span v-if="selected.length && !small" class="value">
        <template v-for="(p, i) in selected" :key="i">
          <span v-if="p">
            {{ overlay ? (i ? 'B · ' : 'A · ') : '' }}步 {{ p.step }} · {{ p.value.toPrecision(6) }}
          </span>
        </template>
      </span>
    </template>
    <span v-else class="no-data">
      {{
        metric === 'validation_loss'
          ? '尚无验证记录'
          : points.length
            ? '此区间没有记录该指标'
            : '等待训练更新'
      }}
    </span>
    <div
      v-if="!small && range && view"
      class="axis-controls"
      title="滚轮缩放，拖动或按住 Shift 滚动平移，双击恢复全程"
    >
      <button aria-label="缩小横坐标" :disabled="!zoom" @click="scale(1.5)"><Minus :size="14" /></button>
      <input
        aria-label="平移曲线"
        type="range"
        :min="range.start"
        :max="range.end - span"
        :disabled="!zoom"
        :value="view.start"
        :aria-valuetext="'第 ' + view.start + ' 到 ' + view.end + ' 步'"
        @input="pan(($event.target as HTMLInputElement).valueAsNumber)"
      />
      <button aria-label="放大横坐标" :disabled="span <= 1" @click="scale(0.65)">
        <Plus :size="14" />
      </button>
      <button
        aria-label="跟随最新记录"
        :disabled="!zoom"
        :aria-pressed="pinned && !!zoom"
        @click="pan(range.end - span)"
      >
        <SkipForward :size="13" />
        最新
      </button>
      <button aria-label="显示全部记录" :disabled="!zoom" @click="fit">
        <Maximize :size="13" />
        全程
      </button>
    </div>
    <div v-if="!small && (loading || failed)" class="loading-history" role="status">
      <template v-if="loading">读取较早的记录…</template>
      <button v-else @click="retryHistory">部分记录未加载 · 重试</button>
    </div>
  </div>
</template>
<style scoped>
.spark {
  display: flex;
  flex: 1;
  min-height: 148px;
  position: relative;
  align-items: center;
  justify-content: center;
  color: var(--sub);
  font-size: 12px;
  padding: 3px 12px 50px 74px;
}
.spark > svg {
  position: absolute;
  top: 4px;
  left: 70px;
  width: calc(100% - 76px);
  height: calc(100% - 55px);
  color: var(--a);
}
.spark.small {
  min-height: 0;
  height: 48px;
  padding: 0;
}
.small > svg {
  inset: 0;
  width: 100%;
  height: 100%;
}
.range,
.steps {
  position: absolute;
  display: flex;
  justify-content: space-between;
}
.range {
  top: 1px;
  bottom: 46px;
  left: 0;
  flex-direction: column;
}
.steps {
  left: 74px;
  bottom: 28px;
  right: 8px;
}
.spark:not(.small) > svg {
  cursor: crosshair;
  touch-action: pan-y;
}
.spark.zoomed > svg {
  cursor: grab;
}
.spark.panning > svg {
  cursor: grabbing;
}
.axis-controls {
  position: absolute;
  display: flex;
  gap: 5px;
  align-items: center;
  inset: auto 4px 0;
}
.axis-controls button,
.loading-history button {
  padding: 3px;
  gap: 4px;
  color: var(--a);
  font-size: 12px;
  white-space: nowrap;
}
.axis-controls input {
  flex: 1;
  min-width: 24px;
  width: 0;
  padding: 0;
  border: 0;
  accent-color: var(--a);
  cursor: ew-resize;
}
.axis-controls input:disabled {
  cursor: default;
}
.loading-history {
  position: absolute;
  top: 6px;
  right: 5px;
  background: var(--panel);
}
.second {
  color: var(--warn);
}
.empty-window {
  pointer-events: none;
}
.value {
  display: grid;
  gap: 2px;
  left: 74px;
  position: absolute;
  top: 8px;
  background: #2d3441e6;
  color: white;
  padding: 3px 7px;
  pointer-events: none;
}
</style>
