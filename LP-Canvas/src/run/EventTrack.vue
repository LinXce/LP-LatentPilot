<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onMounted, ref, onScopeDispose } from 'vue'
import { Database, Images, Activity, Cpu, CirclePause, Box } from '@lucide/vue'
import { categories, eventClusters, type StepEvents } from './curveEvents'
import { width, stepX, type Interval } from './curves'
const props = defineProps<{ groups: StepEvents[]; view: Interval; selected?: number }>()
const emit = defineEmits<{ pick: [step: number]; hover: [events?: StepEvents]; zoom: [range: Interval] }>()
const icons = {
  export: Box,
  checkpoint: Database,
  sample: Images,
  validation: Activity,
  memory: Cpu,
  live: CirclePause,
}
const track = ref<HTMLElement>()
const pixels = ref(width)
let observer: ResizeObserver | undefined
onMounted(() => {
  observer = new ResizeObserver(([entry]) => {
    pixels.value = entry.contentRect.width
  })
  observer.observe(track.value!)
})
onScopeDispose(() => observer?.disconnect())
const clusters = computed(() => eventClusters(props.groups, props.view, pixels.value))
type Cluster = ReturnType<typeof eventClusters>[number]
const label = (entry: Cluster) =>
  entry.count > 1
    ? tx('放大第 {0} 到 {1} 步，含 {2} 个事件步', entry.first.step, entry.end, entry.count)
    : tx('第 {0} 步 · {1}', entry.first.step, entry.first.items.map((e) => e.label).join(tx('、')))
function choose(entry: Cluster) {
  emit('hover')
  if (entry.count > 1) emit('zoom', { start: entry.first.step, end: entry.end })
  else emit('pick', entry.first.step)
}
</script>
<template>
  <div ref="track" class="event-track" :aria-label="tx('曲线事件')">
    <div
      v-for="c in clusters"
      :key="c.first.step"
      class="mark"
      :style="{ left: (100 * c.x) / width + '%', color: categories[c.first.items[0].category].color }"
      :class="{ chosen: selected != null && selected >= c.first.step && selected <= c.end }"
    >
      <button
        type="button"
        :title="label(c)"
        :aria-label="label(c)"
        :data-step="c.first.step"
        :aria-pressed="c.count === 1 ? selected === c.first.step : undefined"
        @pointerenter="c.count === 1 && emit('hover', c.first)"
        @pointerleave="emit('hover')"
        @focus="c.count === 1 && emit('hover', c.first)"
        @blur="emit('hover')"
        @click="choose(c)"
      >
        <template v-if="c.count > 1">{{ c.count > 99 ? '99+' : c.count }}</template>
        <template v-else>
          <component :is="icons[c.first.items[0].category]" :size="13" />
          <i v-if="c.first.items.length > 1"></i>
        </template>
      </button>
    </div>
    <span
      v-if="selected != null && selected >= view.start && selected <= view.end"
      class="cursor"
      :style="{ left: (100 * stepX(selected, view)) / width + '%' }"
    ></span>
  </div>
</template>
<style scoped>
.event-track {
  position: absolute;
  left: var(--gutter);
  right: 6px;
  top: 1px;
  bottom: 51px;
  pointer-events: none;
}
.mark,
.cursor {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 0;
}
.mark::after,
.cursor {
  content: '';
  position: absolute;
  top: 21px;
  bottom: 0;
  border-left: 1px dashed currentColor;
  opacity: 0.42;
}
.chosen::after {
  display: none;
}
.cursor {
  color: var(--a);
  opacity: 0.9;
}
.mark button {
  position: absolute;
  transform: translateX(-50%);
  border: 1px solid color-mix(in srgb, currentColor 25%, transparent);
  border-radius: var(--radius-sm);
  background: var(--surface);
  font-size: 10px;
  font-weight: 600;
  color: inherit;
  pointer-events: auto;
  justify-content: center;
  width: 21px;
  height: 20px;
  padding: 0;
}
.mark button:hover,
.mark button:focus-visible,
.chosen button {
  background: var(--active);
  color: var(--a);
  border-color: var(--a);
}
.mark i {
  position: absolute;
  width: 5px;
  height: 5px;
  right: -1px;
  top: -1px;
  border-radius: 50%;
  background: currentColor;
}
</style>
