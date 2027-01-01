<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, useId, watch } from 'vue'
import { Minus, Plus, Maximize, SkipForward } from '@lucide/vue'
import type { Progress } from './protocol'
import type { StepEvents } from './curveEvents'
import EventTrack from './EventTrack.vue'
import {
  width,
  height,
  margin,
  metrics,
  project,
  trendPath,
  axisTicks,
  extent,
  stepX,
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
    metricLabel?: string
    run?: string
    otherRun?: string
    events?: StepEvents[]
    eventStep?: number
  }>(),
  { metric: 'loss' },
)
const emit = defineEmits<{ pickEvent: [step: number] }>()
const hoverEvent = ref<StepEvents>()
const hasEvents = computed(() => !!props.events?.length)
const byStep = computed(() => new Map(props.events?.map((group) => [group.step, group])))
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
const range = computed(() => {
  const bounds = extent(readings.value)
  const events = props.events
  if (!bounds || !events?.length) return bounds
  return { start: Math.min(bounds.start, events[0].step), end: Math.max(bounds.end, events.at(-1)!.step) }
})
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
const fillId = 'curve-' + useId()
// Keep comparisons, schedule changes and sparse validation records literal.
const lines = computed(() =>
  chart.value?.lines.map(({ points }) => {
    const smooth =
      !props.small &&
      !props.overlay &&
      props.metric !== 'lr' &&
      props.metric !== 'validation_loss' &&
      props.metric !== 'allocated_mib' &&
      props.metric !== 'reserved_mib' &&
      points.length > 2 &&
      points.length <= width / 2
    const path = smooth ? trendPath(points) : ''
    const coordinates = smooth ? '' : points.map((p) => p.x.toFixed(2) + ',' + p.y.toFixed(2)).join(' ')
    const area = path ? path + 'V' + height + 'H' + points[0].x.toFixed(2) + 'Z' : ''
    return { points, coordinates, path, area }
  }),
)
const selected = computed(() => {
  const step = hoverEvent.value?.step
  const pos = step != null && view.value ? stepX(step, view.value) : x.value
  if (pos == null) return []
  return (
    chart.value?.lines.map((l) => {
      const point = l.at(pos)
      return step == null || step === point?.step ? point : undefined
    }) ?? []
  )
})
const anchor = computed(
  () =>
    selected.value.find((point) => point != null) ??
    (hoverEvent.value && view.value
      ? { x: stepX(hoverEvent.value.step, view.value), y: height / 2, step: hoverEvent.value.step }
      : undefined),
)
const matches = computed(() => anchor.value && byStep.value.get(anchor.value.step))
const axis = computed(() =>
  chart.value && !props.small ? axisTicks(chart.value.min, chart.value.max) : undefined,
)
const gesture = ref<{ id: number; x: number; start: number; width: number }>()
function fit() {
  x.value = undefined
  hoverEvent.value = undefined
  pinned.value = false
  gesture.value = undefined
  zoom.value = undefined
}
watch(() => [props.run, props.otherRun, props.metric], fit)
watch([byStep, view], ([lookup, window]) => {
  const step = hoverEvent.value?.step
  if (step != null)
    hoverEvent.value = window && step >= window.start && step <= window.end ? lookup.get(step) : undefined
})
watch(
  () => props.eventStep,
  (step) => {
    const current = view.value
    if (step != null && current && (step < current.start || step > current.end)) pan(step - span.value / 2)
  },
)
function apply(next: Interval) {
  const full = range.value!
  zoom.value = next.start === full.start && next.end === full.end ? undefined : next
  pinned.value = !!zoom.value && next.end === full.end
  x.value = undefined
  hoverEvent.value = undefined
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
  <div
    class="spark"
    :class="{ small, zoomed: zoom, panning: gesture, 'with-events': hasEvents }"
    :style="{ '--columns': axis?.columns }"
  >
    <template v-if="view">
      <svg
        :viewBox="'0 0 ' + width + ' ' + height"
        preserveAspectRatio="none"
        :aria-label="metricLabel ?? metrics[metric]"
        @wheel="wheel"
        @pointerdown="start"
        @lostpointercapture="gesture = undefined"
        @dblclick="fit"
        @pointermove="!small && cursor($event)"
        @pointerleave="x = undefined"
      >
        <defs v-if="lines?.[0]?.area">
          <linearGradient :id="fillId" x1="0" x2="0" y1="0" y2="1">
            <stop stop-color="currentColor" stop-opacity="0.13" />
            <stop offset="1" stop-color="currentColor" stop-opacity="0" />
          </linearGradient>
        </defs>
        <g v-if="axis" stroke="var(--line)" stroke-width="1" stroke-dasharray="4 5">
          <line
            v-for="tick in axis.ticks"
            :key="tick.y"
            vector-effect="non-scaling-stroke"
            :x1="margin"
            :x2="width - margin"
            :y1="tick.y"
            :y2="tick.y"
          />
        </g>
        <g v-for="(line, i) in lines" :key="i" :class="{ second: i === 1 }">
          <path v-if="line.area" :d="line.area" :fill="'url(#' + fillId + ')'" />
          <path
            v-if="line.path"
            :d="line.path"
            class="trend"
            fill="none"
            stroke="currentColor"
            stroke-width="1.75"
            vector-effect="non-scaling-stroke"
          />
          <polyline
            v-else-if="line.points.length"
            :points="line.coordinates"
            fill="none"
            stroke="currentColor"
            stroke-width="1.65"
            :stroke-dasharray="i === 1 ? '7 3' : undefined"
            stroke-linejoin="round"
            vector-effect="non-scaling-stroke"
          />
          <template
            v-if="
              line.points.length === 1 ||
              (!small && metric === 'validation_loss' && line.points.length <= 12)
            "
          >
            <circle
              v-for="point in line.points"
              :key="point.step"
              :cx="point.x"
              :cy="point.y"
              r="0.01"
              vector-effect="non-scaling-stroke"
              stroke="currentColor"
              :stroke-width="line.points.length === 1 ? 6 : 4"
            />
          </template>
          <line
            v-if="selected[i]"
            :x1="selected[i]!.x"
            :x2="selected[i]!.x"
            y1="0"
            :y2="height"
            stroke="currentColor"
            opacity="0.45"
            vector-effect="non-scaling-stroke"
          />
          <line
            v-if="selected[i]"
            :x1="selected[i]!.x"
            :x2="selected[i]!.x"
            :y1="selected[i]!.y"
            :y2="selected[i]!.y"
            stroke="currentColor"
            stroke-linecap="round"
            stroke-width="6"
            vector-effect="non-scaling-stroke"
          />
        </g>
      </svg>
      <EventTrack
        v-if="events?.length"
        :groups="events"
        :view="view"
        :selected="eventStep"
        @pick="emit('pickEvent', $event)"
        @hover="hoverEvent = $event"
        @zoom="apply"
      />
      <span v-if="!small && !chart" class="empty-window">{{ tx('此区间没有记录该指标') }}</span>
      <div v-if="axis" class="range">
        <span
          v-for="tick in axis.ticks"
          :key="tick.y"
          :class="{ middle: tick.middle }"
          :title="tick.label"
          :style="{ top: (tick.y / height) * 100 + '%' }"
        >
          {{ tick.label }}
        </span>
      </div>
      <div v-if="!small" class="steps">
        <span>{{ tx('步 {0}', view.start) }}</span>
        <span>{{ view.end }}</span>
      </div>
      <div v-if="anchor && !small" class="readout">
        <span
          class="value"
          :class="{ flip: anchor.x > width / 2 }"
          :style="{ '--x': anchor.x / width, '--y': anchor.y / height }"
        >
          <template v-for="(p, i) in selected" :key="i">
            <span v-if="p" :class="{ 'second-value': i === 1 }">
              {{
                tx(
                  '{0}步 {1} · {2}',
                  overlay ? (i ? 'B · ' : 'A · ') : '',
                  p.step,
                  p.value.toPrecision(axis?.digits ?? 6),
                )
              }}
            </span>
          </template>
          <span v-if="matches && !selected[0]">{{ tx('步 {0} · 该步没有此指标', matches.step) }}</span>
          <small v-if="matches" class="near-events">
            {{ matches.items.map((item) => item.label).join(' · ') }}
          </small>
        </span>
      </div>
    </template>
    <span v-else class="no-data">
      {{
        metric === 'validation_loss'
          ? tx('尚无验证记录')
          : (metric === 'allocated_mib' || metric === 'reserved_mib') && points.length
            ? tx('此任务没有逐步显存记录')
            : points.length
              ? tx('此区间没有记录该指标')
              : tx('等待训练更新')
      }}
    </span>
    <div
      v-if="!small && range && view"
      class="axis-controls"
      :title="tx('滚轮缩放，拖动或按住 Shift 滚动平移，双击恢复全程')"
    >
      <button :aria-label="tx('缩小横坐标')" :disabled="!zoom" @click="scale(1.5)">
        <Minus :size="14" />
      </button>
      <input
        :aria-label="tx('平移曲线')"
        type="range"
        :min="range.start"
        :max="range.end - span"
        :disabled="!zoom"
        :value="view.start"
        :aria-valuetext="tx('第 {0} 到 {1} 步', view.start, view.end)"
        @input="pan(($event.target as HTMLInputElement).valueAsNumber)"
      />
      <button :aria-label="tx('放大横坐标')" :disabled="span <= 1" @click="scale(0.65)">
        <Plus :size="14" />
      </button>
      <button
        :aria-label="tx('跟随最新记录')"
        :disabled="!zoom"
        :aria-pressed="pinned && !!zoom"
        @click="pan(range.end - span)"
      >
        <SkipForward :size="13" />
        {{ tx('最新') }}
      </button>
      <button :aria-label="tx('显示全部记录')" :disabled="!zoom" @click="fit">
        <Maximize :size="13" />
        {{ tx('全程') }}
      </button>
    </div>
    <div v-if="!small && (loading || failed)" class="loading-history" role="status">
      <template v-if="loading">{{ tx('读取较早的记录…') }}</template>
      <button v-else @click="retryHistory">{{ tx('部分记录未加载 · 重试') }}</button>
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
  --gutter: min(44%, max(70px, calc(var(--columns, 0) * 1ch + 8px)));
  padding: 3px 12px 50px 74px;
  --event-space: 0px;
}
.spark.with-events {
  --event-space: 23px;
  min-height: 191px;
}
.spark > svg,
.readout {
  position: absolute;
  top: calc(4px + var(--event-space));
  left: var(--gutter);
  width: calc(100% - var(--gutter) - 6px);
  height: calc(100% - 55px - var(--event-space));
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
  inset: calc(4px + var(--event-space)) auto 51px 0;
  width: calc(var(--gutter) - 2px);
  container-type: size;
  pointer-events: none;
}
.range span {
  position: absolute;
  max-width: 100%;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  transform: translateY(-50%);
}
@container (height < 120px) {
  .range span.middle {
    display: none;
  }
}
.steps {
  left: calc(var(--gutter) + 4px);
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
  gap: 8px;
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
.readout {
  container-type: size;
  pointer-events: none;
}
.value {
  /* Position against the plot, without measuring text on pointer moves. */
  --offset-x: 12px;
  display: grid;
  width: max-content;
  max-width: 100%;
  transform: translate(
    clamp(0px, calc(100cqi * var(--x) + var(--offset-x)), 100cqi - 100%),
    clamp(0px, calc(100cqb * var(--y) - 50%), 100cqb - 100%)
  );
  gap: 4px;
  padding: 8px 12px;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: var(--surface);
  box-shadow: var(--shadow-item);
  color: var(--fg);
  pointer-events: none;
}
.value.flip {
  --offset-x: calc(-100% - 12px);
}
.near-events {
  max-width: 32em;
  color: var(--sub);
  white-space: normal;
  overflow-wrap: anywhere;
  font-size: 12px;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.value > span {
  display: flex;
  align-items: center;
  gap: 8px;
  overflow-wrap: anywhere;
}
.value > span::before {
  content: '';
  flex: none;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--a);
}
.value > span.second-value::before {
  background: var(--warn);
}
</style>
