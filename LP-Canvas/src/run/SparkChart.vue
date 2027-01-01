<script setup lang="ts">
import { computed, ref } from 'vue'
import type { Progress } from './protocol'
import { width, height, margin, metrics, geometry, closest, type Metric } from './curves'
const props = withDefaults(
  defineProps<{ points: Progress[]; overlay?: Progress[]; small?: boolean; metric?: Metric }>(),
  { metric: 'loss' },
)
const x = ref<number>()
const chart = computed(() =>
  geometry(props.overlay ? [props.points, props.overlay] : [props.points], props.metric),
)
const selected = computed(() =>
  x.value == null ? [] : (chart.value?.lines.map((l) => closest(l.points, x.value!)) ?? []),
)
function cursor(e: PointerEvent) {
  const box = (e.currentTarget as SVGElement).getBoundingClientRect()
  if (box.width) x.value = ((e.clientX - box.left) * width) / box.width
}
</script>
<template>
  <div class="spark" :class="{ small }" @pointerleave="x = undefined">
    <template v-if="chart">
      <svg
        :viewBox="'0 0 ' + width + ' ' + height"
        preserveAspectRatio="none"
        :aria-label="metrics[metric]"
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
        <g v-for="(line, i) in chart.lines" :key="i" :class="{ second: i === 1 }">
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
      <div v-if="!small" class="range">
        <span>{{ chart.max.toPrecision(4) }}</span>
        <span>{{ chart.min.toPrecision(4) }}</span>
      </div>
      <div v-if="!small" class="steps">
        <span>步 {{ chart.start }}</span>
        <span>{{ chart.end }}</span>
      </div>
      <span v-if="selected.length && !small" class="value">
        <template v-for="(p, i) in selected" :key="i">
          <span v-if="p">
            {{ overlay ? (i ? 'B · ' : 'A · ') : '' }}步 {{ p.step }} · {{ p.value.toPrecision(6) }}
          </span>
        </template>
      </span>
    </template>
    <span v-else>
      {{
        metric === 'validation_loss'
          ? '尚无验证记录'
          : points.length
            ? '此区间没有记录该指标'
            : '等待训练更新'
      }}
    </span>
  </div>
</template>
<style scoped>
.spark {
  display: flex;
  flex: 1;
  min-height: 90px;
  position: relative;
  align-items: center;
  justify-content: center;
  color: var(--sub);
  font-size: 12px;
  padding: 3px 12px 24px 74px;
}
.spark svg {
  position: absolute;
  top: 4px;
  left: 70px;
  width: calc(100% - 76px);
  height: calc(100% - 29px);
  color: var(--a);
}
.spark.small {
  min-height: 0;
  height: 48px;
  padding: 0;
}
.small svg {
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
  bottom: 20px;
  left: 0;
  flex-direction: column;
}
.steps {
  left: 74px;
  bottom: 2px;
  right: 8px;
}
.second {
  color: var(--warn);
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
