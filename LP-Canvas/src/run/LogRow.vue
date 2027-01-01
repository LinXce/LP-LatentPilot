<script setup lang="ts">
import { computed } from 'vue'
import { ChartLine } from '@lucide/vue'
import { tx } from '../i18n/core.ts'
import { marker, type Marker } from './curveEvents'
import { eventText, eventTime, jobSummary, memorySummary } from './logs'
import { operatorReport } from './operatorEvents'
import type { EventRow } from './protocol'

// A stream append preserves the identity of every remaining row. Expensive
// labels, timestamps and operator details only need to render for new rows.
const { row } = defineProps<{ row: EventRow; focused: boolean }>()
const emit = defineEmits<{ locate: [mark: Marker] }>()
const mark = computed(() => marker(row))
const operator = computed(() => operatorReport(row))
const summary = computed(() => operator.value?.title ?? jobSummary(row) ?? memorySummary(row))
const lines = computed(() => operator.value?.lines)
</script>
<template>
  <div class="log-line" :data-event="row.event" :class="{ 'is-focus': focused }">
    <small>{{ row.seq }}</small>
    <time>{{ eventTime(row.time) }}</time>
    <details v-if="summary">
      <summary>{{ summary }}</summary>
      <template v-if="lines?.length">
        <ul class="operator-lines">
          <li v-for="line in lines" :key="line">{{ line }}</li>
        </ul>
        <details class="raw-event">
          <summary>{{ tx('原始记录') }}</summary>
          <span>{{ eventText(row) }}</span>
        </details>
      </template>
      <span v-else>{{ eventText(row) }}</span>
    </details>
    <span v-else>{{ eventText(row) }}</span>
    <button
      v-if="mark"
      class="chart-link"
      :title="tx('在曲线定位第 {0} 步', mark.step)"
      @click="emit('locate', mark)"
    >
      <ChartLine :size="13" />
      {{ tx('曲线') }}
    </button>
  </div>
</template>
<style scoped>
.log-line {
  padding: 4px 8px;
  border-radius: var(--radius-sm);
  display: grid;
  grid-template-columns: 40px 68px minmax(0, 1fr) auto;
  gap: 8px;
  overflow-wrap: anywhere;
  font: 12px/1.75 var(--mono);
  font-variant-numeric: tabular-nums;
}
.log-line.is-focus {
  background: var(--active);
  box-shadow: inset 3px 0 var(--a);
}
.chart-link {
  align-self: start;
  font: 12px var(--sans);
  color: var(--a);
  padding: 3px 5px;
  gap: 4px;
}
.log-line:hover {
  background: var(--panel);
}
.log-line summary {
  color: var(--a);
  cursor: pointer;
}
.operator-lines {
  list-style: none;
  margin: 6px 0;
  padding: 2px 0 2px 12px;
  border-left: 2px solid var(--line);
  font-family: var(--sans);
  line-height: 1.9;
}
.log-line .raw-event summary {
  color: var(--sub);
}
.log-line details span {
  display: block;
  margin: 4px 0;
  white-space: pre-wrap;
}
.log-line small,
.log-line time {
  color: var(--sub);
  font-size: 12px;
}
.log-line[data-event='warning'],
.log-line[data-event='sample_error'] {
  color: var(--warn);
}
.log-line[data-event='checkpoint'],
.log-line[data-event='export'] {
  color: var(--a);
}
</style>
