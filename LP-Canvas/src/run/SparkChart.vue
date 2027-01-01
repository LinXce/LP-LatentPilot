<script setup lang="ts">
import { computed, ref } from 'vue'
import type { Progress } from './protocol'
const props = withDefaults(
  defineProps<{ points: Progress[]; small?: boolean; metric?: 'loss' | 'lr' | 'it_per_sec' }>(),
  { metric: 'loss' },
)
const hover = ref(-1)
const width = 680,
  height = 129,
  margin = 6
const geometry = computed(() => {
  const rows = props.points,
    values = rows.map((p) => p[props.metric])
  const min = Math.min(...values),
    max = Math.max(...values)
  const points = values.map((y, i) => [
    margin + ((width - 2 * margin) * i) / Math.max(1, values.length - 1),
    margin + (height - 2 * margin) * (1 - (max === min ? 0.5 : (y - min) / (max - min))),
  ])
  const d = points.map(([x, y]) => x.toFixed(1) + ',' + y.toFixed(1)).join(' ')
  return { d, points, min, max }
})
function cursor(e: PointerEvent) {
  const element = (e.currentTarget as HTMLElement).querySelector('svg')
  if (!element) return
  const rect = element.getBoundingClientRect()
  hover.value = Math.min(
    props.points.length - 1,
    Math.max(0, Math.round(((e.clientX - rect.left) / rect.width) * (props.points.length - 1))),
  )
}
</script>
<template>
  <div class="spark" :class="{ small }" @pointermove="!small && cursor($event)" @pointerleave="hover = -1">
    <template v-if="points.length">
      <svg :viewBox="'0 0 ' + width + ' ' + height" preserveAspectRatio="none">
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
        <polyline
          :points="geometry.d"
          fill="none"
          stroke="currentColor"
          stroke-width="1.65"
          stroke-linejoin="round"
          vector-effect="non-scaling-stroke"
        />
        <circle
          v-if="points.length === 1"
          :cx="margin"
          :cy="geometry.points[0][1]"
          r="3.2"
          fill="currentColor"
        />
        <line
          v-if="geometry.points[hover]"
          :x1="geometry.points[hover][0]"
          :x2="geometry.points[hover][0]"
          y1="0"
          :y2="height"
          stroke="currentColor"
        />
      </svg>
      <div v-if="!small" class="range">
        <span>{{ geometry.max.toPrecision(4) }}</span>
        <span>{{ geometry.min.toPrecision(4) }}</span>
      </div>
      <div v-if="!small" class="steps">
        <span>步 {{ points[0].step }}</span>
        <span>{{ points.at(-1)!.step }}</span>
      </div>
      <span v-if="points[hover] && !small" class="value">
        步 {{ points[hover].step }} · {{ points[hover][metric].toPrecision(6) }}
      </span>
    </template>
    <span v-else>等待训练更新</span>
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
.value {
  position: absolute;
  top: 8px;
  background: #2d3441e6;
  color: white;
  padding: 3px 7px;
  border-radius: 4px;
  pointer-events: none;
}
</style>
