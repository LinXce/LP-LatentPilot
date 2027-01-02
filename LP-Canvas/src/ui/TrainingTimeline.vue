<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, shallowRef } from 'vue'
import { ChartNoAxesCombined } from '@lucide/vue'
import { api } from '../client'
import { epochAt, stepRange, windowAt } from '../flow/dataTimeline'
import { errorMessage } from '../format'
import {
  eventMarks,
  laneNames,
  laneSummary,
  nextEvent,
  type LaneKey,
  type Timeline,
} from '../flow/timeline'
import { currentStep, finished, type Run } from '../run/protocol'

const props = defineProps<{ value?: Timeline; run?: Run }>()
const fetched = shallowRef<Timeline>()
const open = ref(false)
const pending = ref(false)
const error = ref('')
const plan = computed(() => props.value || fetched.value)
async function toggle(e: Event) {
  open.value = (e.target as HTMLDetailsElement).open
  if (!open.value || !props.run || plan.value || pending.value) return
  pending.value = true
  error.value = ''
  try {
    fetched.value = await api<Timeline>('/runs/' + props.run.id + '/timeline')
    if (!fetched.value) error.value = tx('等待引擎确认批次和更新步数。')
  } catch (err) {
    error.value = errorMessage(err)
  } finally {
    pending.value = false
  }
}
const cursor = computed(() => (props.run ? currentStep(props.run) : undefined))
const position = (step: number) => {
  const p = plan.value!
  return Math.max(0, Math.min(100, ((step - p.start) * 100) / (p.end - p.start)))
}
const peak = computed(() => Math.max(0, ...plan.value!.rates.map((r) => r[1])))
const line = computed(() =>
  plan
    .value!.rates.map(([s, rate]) => position(s) + ',' + (49 - (rate * 46) / (peak.value || 1)))
    .join(' '),
)
const lanes = computed(() => {
  const p = plan.value!
  return (Object.keys(laneNames) as LaneKey[]).flatMap((key) => {
    const lane = p.lanes[key]
    if (!lane && key === 'validation') return []
    const marks = lane ? eventMarks(p, lane) : []
    const next =
      lane && props.run && !finished(props.run.status)
        ? nextEvent(p, lane, props.run.status === 'queued' ? p.start - 1 : (cursor.value ?? p.start))
        : undefined
    return [
      {
        key,
        name: laneNames[key],
        marks,
        next,
        caption: lane ? laneSummary(p, key, lane) : tx('未启用'),
        count: lane?.count ?? 0,
        dense: !!lane && marks.length < lane.count,
      },
    ]
  })
})
const hover = ref<number>()
function inspect(e: PointerEvent) {
  const rect = (e.currentTarget as HTMLElement).getBoundingClientRect()
  const p = plan.value!
  hover.value =
    p.start + Math.round((p.end - p.start) * Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)))
}
const marker = computed(() => hover.value ?? cursor.value)
const description = computed(() => {
  const s = marker.value
  if (s == null) return ''
  const p = plan.value!
  const stage = windowAt(p, s)
  const due = lanes.value.filter((row) => {
    const lane = p.lanes[row.key]
    return lane && nextEvent(p, lane, s - 1) === s
  })
  return [
    hover.value == null ? tx('当前') : tx('查看'),
    tx('第 {0} 步', s),
    tx('第 {0} 轮', Math.max(1, epochAt({ data_stages: p.data_stages, steps_per_epoch: p.per }, s))),
    ...(stage ? [tx('数据集阶段') + ' · ' + stepRange(stage.start, stage.end)] : []),
    ...due.map((d) => d.name),
  ].join(' · ')
})
</script>
<template>
  <details class="training-timeline" @toggle="toggle">
    <summary>
      <ChartNoAxesCombined :size="16" />
      {{ tx('训练计划') }}
      <small v-if="plan">
        {{
          tx(
            '{0}{1} 步 · {2} 轮',
            plan.start ? tx('从第 {0} 步续训 · ', plan.start) : '',
            plan.end.toLocaleString(),
            epochAt({ data_stages: plan.data_stages, steps_per_epoch: plan.per }, plan.end),
          )
        }}
      </small>
      <span class="toggle-label">{{ open ? tx('收起') : tx('展开') }}</span>
    </summary>
    <p v-if="pending">{{ tx('正在读取训练计划…') }}</p>
    <p v-else-if="error">{{ error }}</p>
    <template v-else-if="plan && open">
      <div class="calendar">
        <div class="calendar-body" @pointermove="inspect" @pointerleave="hover = undefined">
          <div class="calendar-row lr">
            <span class="row-label">
              {{ tx('学习率') }}
              <small>{{ tx('峰值 {0}', peak.toPrecision(3)) }}</small>
            </span>
            <svg
              viewBox="0 0 100 52"
              preserveAspectRatio="none"
              role="img"
              :aria-label="tx('计划学习率曲线')"
            >
              <g v-for="section in plan.sections" :key="section.start">
                <rect
                  v-if="section.warm >= section.start"
                  :x="position(section.start - 1)"
                  :width="position(section.warm) - position(section.start - 1)"
                  y="0"
                  height="52"
                  fill="currentColor"
                  opacity=".12"
                />
                <path
                  v-if="section.end !== plan.end"
                  :d="'M' + position(section.end) + ' 0 v52'"
                  stroke="currentColor"
                  stroke-dasharray="3 3"
                  vector-effect="non-scaling-stroke"
                />
              </g>
              <polyline
                :points="line"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
                vector-effect="non-scaling-stroke"
              />
              <line
                v-if="plan.rates.length === 1"
                x1="0"
                x2="100"
                y1="3"
                y2="3"
                stroke="currentColor"
                stroke-width="2"
                vector-effect="non-scaling-stroke"
              />
            </svg>
          </div>
          <div v-if="plan.data_stages?.length" class="calendar-row lane data-switches">
            <span class="row-label">{{ tx('数据集阶段') }}</span>
            <i
              v-for="row in plan.data_stages.filter((r) => r.end > plan!.start)"
              :key="row.start"
              :style="{
                left: position(row.start - 1) + '%',
                width: position(row.end) - position(row.start - 1) + '%',
              }"
              :title="stepRange(row.start, row.end) + ' · ' + tx('{0} 步 / 轮', row.steps_per_epoch)"
            />
          </div>
          <div v-for="row in lanes" :key="row.key" class="calendar-row lane" :class="row.key">
            <span class="row-label">
              {{ row.name }}
              <small>{{ tx('{0} 次', row.count) }}</small>
            </span>
            <i
              v-for="step in row.marks"
              :key="step"
              :style="{ left: position(step) + '%' }"
              :title="tx('{0} · 第 {1} 步', row.name, step)"
            />
            <span v-if="!row.count" class="no-event">{{ row.caption }}</span>
          </div>
          <i v-if="cursor != null" class="cursor" :style="{ left: position(cursor) + '%' }" />
          <i v-if="hover != null" class="cursor inspect" :style="{ left: position(hover) + '%' }" />
        </div>
        <div class="marks">
          <span>{{ tx('{0} 步', plan.start) }}</span>
          <span v-if="plan.data_stages?.length">{{ tx('{0} 个数据集阶段', plan.data_stages.length) }}</span>
          <span v-else>{{ tx('{0} 步 / 轮', plan.per) }}</span>
          <span>{{ tx('{0} 步', plan.end) }}</span>
        </div>
      </div>
      <div class="legend">
        <b>{{ description || tx('悬停查看指定步数的计划') }}</b>
        <span v-if="plan.sections.some((s) => s.warm >= s.start)">{{ tx('浅色为学习率预热') }}</span>
        <span v-if="plan.sections.length > 1">{{ tx('虚线为阶段边界') }}</span>
        <span v-if="lanes.some((l) => l.dense)">{{ tx('密集标记已合并，次数按实际计划计算') }}</span>
      </div>
      <div v-for="row in lanes.filter((l) => l.count)" :key="row.key" class="schedule">
        <strong>{{ row.name }}</strong>
        <span>{{ row.caption }}</span>
        <b v-if="row.next === plan.start">{{ tx('开始训练时触发') }}</b>
        <b v-else-if="row.next != null">
          {{ tx('下次第 {0} 步 · 还差 {1} 步', row.next, row.next - (cursor ?? 0)) }}
        </b>
      </div>
      <p v-if="plan.minutes">{{ tx('按分钟保存的检查点另计，不占用上面的计划次数。') }}</p>
    </template>
  </details>
</template>
<style scoped>
.training-timeline {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  color: var(--fg);
  font-size: 13px;
  padding: 0 12px;
  margin: 10px 0;
  min-width: 0;
}
summary {
  display: flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
  font-weight: 600;
  min-height: 40px;
  flex-wrap: wrap;
}
.toggle-label {
  margin-left: auto;
  color: var(--a);
  font-size: 12px;
}
small,
.legend,
p,
.marks,
.schedule {
  font-size: 12px;
  font-weight: 400;
  color: var(--sub);
  line-height: 1.6;
}
.calendar {
  --label-width: 96px;
  padding: 8px 6px 4px var(--label-width);
}
.calendar:lang(en) {
  --label-width: 144px;
}
.calendar-body {
  position: relative;
  cursor: crosshair;
  background: repeating-linear-gradient(90deg, var(--line) 0 1px, transparent 1px 25%);
  border-right: 1px solid var(--line);
}
.calendar-row {
  position: relative;
  border-bottom: 1px solid var(--line);
}
.lr svg {
  display: block;
  width: 100%;
  height: 52px;
  color: var(--a);
  overflow: visible;
}
.row-label {
  position: relative;
  left: calc(-1 * var(--label-width));
  font-weight: 600;
  font-size: 12px;
  display: flex;
  gap: 0 4px;
  width: calc(var(--label-width) - 2px);
  flex-shrink: 0;
  align-items: center;
  flex-wrap: wrap;
}
.lr .row-label {
  position: absolute;
  top: 50%;
  transform: translateY(-50%);
  display: grid;
  gap: 4px;
}
.lane {
  /* A translated label or a long event count may need a second line. */
  display: flex;
  align-items: center;
  min-height: 28px;
  color: var(--a);
}
.lane i {
  position: absolute;
  top: calc(50% - 7px);
  width: 4px;
  height: 13px;
  margin-left: -2px;
  background: currentColor;
  border-radius: 2px;
}
.states {
  color: var(--success);
}
.images {
  color: var(--warn);
}
.validation {
  color: var(--sub);
}
.no-event {
  position: absolute;
  inset: 5px;
  color: var(--sub);
  font-size: 12px;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
.cursor {
  position: absolute;
  top: 0;
  bottom: 0;
  border-left: 2px solid var(--fg);
  pointer-events: none;
}
.inspect {
  border-left: 1px dashed var(--fg);
}
.marks,
.legend,
.schedule {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 10px;
}
.marks {
  justify-content: space-between;
  margin-top: 4px;
}
.legend {
  background: var(--panel);
  padding: 5px 8px;
  margin: 6px 0;
}
b {
  color: var(--a);
}
.schedule strong {
  min-width: 46px;
  color: var(--fg);
}
.schedule b {
  margin-left: auto;
}
.schedule {
  margin: 5px 0;
}
.schedule:last-child {
  margin-bottom: 12px;
}
.lane.data-switches i {
  background: var(--a);
  border-right: 2px solid var(--panel);
  height: 10px;
  margin-left: 0;
  opacity: 0.42;
  transform: none;
}
.lane.data-switches i:nth-of-type(even) {
  opacity: 0.85;
}
</style>
