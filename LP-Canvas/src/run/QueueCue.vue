<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, watch, shallowRef } from 'vue'
import { ArrowUpRight, CircleAlert, CircleCheck, Pause } from '@lucide/vue'
import {
  activeCount,
  compactRun,
  executing,
  labels,
  panel,
  paused,
  reachedEnd,
  lost,
  target,
  live,
  runs,
} from './state'
import { detail, connected } from './monitor'
import { finished } from './protocol'
import { followTask, latestResult, resultLine, runningLine, type Outcome } from './queueHints'
import { locateRun, locating } from './locate'

const unavailable = computed(() => lost.value || !connected.value)
const chosen = computed(() => {
  if (!detail.value) return compactRun.value
  const row = target.value
  if (row && !finished(row.status) && row.status !== 'queued') return row
  return live.value.find((r) => r.status !== 'queued')
})
// Keep just the identity of a live task. Last-viewed history and the newest
// submission can both be unrelated to the run which has just finished.
const tracked = shallowRef<Outcome>()
watch(
  [panel, activeCount, labels, () => target.value?.id],
  ([shown, count], [, before]) => {
    if (shown || (count && !before)) tracked.value = undefined
    if (shown || !count || tracked.value) return
    const candidate = followTask(target.value, labels.value ?? runs.value)
    if (candidate) tracked.value = { id: candidate.id, name: candidate.name, status: candidate.status }
  },
  { immediate: true },
)
const result = computed(() => latestResult(tracked.value, labels.value ?? runs.value, target.value))
const summary = computed<{
  name?: string
  phase: string
  steps?: string
  detail?: string
  percent?: number
}>(() => {
  if (unavailable.value) return { phase: tx('状态待确认'), detail: tx('检查连接') }
  if (reachedEnd.value)
    return {
      phase: tracked.value ? resultLine(result.value) : tx('队列已空 · 最近结束'),
      name: tracked.value?.name,
    }
  const row = chosen.value
  if (row && !finished(row.status) && row.status !== 'queued')
    return { ...runningLine(row), name: row.name }
  if (paused.value && !executing.value) return { phase: tx('等待恢复出队'), detail: tx('查看队列') }
  return { phase: executing.value ? tx('执行中') : tx('等待执行'), detail: tx('查看队列') }
})
const caption = computed(() =>
  [summary.value.name, summary.value.phase, summary.value.steps, summary.value.detail]
    .filter(Boolean)
    .join(' · '),
)
function open() {
  if (reachedEnd.value) {
    // A paused monitor stream may have ended in the background. Fetch a
    // fresh detail by its original id before deciding which tab to display.
    void locateRun('result', tracked.value?.id)
  } else void locateRun('head')
}
</script>
<template>
  <button
    v-if="!panel && (activeCount || reachedEnd || lost)"
    class="queue-cue"
    :disabled="locating"
    :title="caption"
    :aria-label="caption"
    :class="{
      warn: unavailable || (reachedEnd && result && ['failed', 'interrupted'].includes(result.status)),
    }"
    @click="open"
  >
    <CircleAlert v-if="unavailable" :size="14" />
    <CircleCheck v-else-if="reachedEnd && result?.status === 'succeeded'" :size="14" />
    <Pause v-else-if="paused && !executing && !reachedEnd" :size="13" />
    <span v-if="summary.name" class="cue-name">{{ summary.name }}</span>
    <strong>{{ summary.phase }}</strong>
    <span v-if="summary.steps" class="cue-steps">{{ summary.steps }}</span>
    <span v-if="summary.percent != null" class="cue-percent">{{ Math.floor(summary.percent) }}%</span>
    <span v-if="summary.detail" class="cue-extra">{{ summary.detail }}</span>
    <ArrowUpRight :size="13" />
    <i v-if="summary.percent != null" :style="{ width: summary.percent + '%' }" />
  </button>
</template>
<style scoped>
.queue-cue {
  min-width: 0;
  position: relative;
  gap: 10px;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  padding: 5px 7px;
  overflow: hidden;
  color: var(--a);
  background: var(--raised);
}
.queue-cue.warn {
  color: var(--warn);
}
.queue-cue strong,
.bar .queue-cue .cue-name {
  display: block;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  font-weight: 550;
}
.queue-cue .cue-name {
  max-width: 16ch;
}
.queue-cue svg {
  flex: none;
}
.queue-cue .cue-steps {
  flex-shrink: 0;
}
.queue-cue i {
  position: absolute;
  height: 2px;
  left: 0;
  bottom: 0;
  background: currentColor;
}
.bar .queue-cue .cue-extra {
  color: var(--muted);
}
@media (max-width: 1120px) {
  .bar .queue-cue .cue-extra {
    display: none;
  }
}
@media (max-width: 740px) {
  .bar .queue-cue .cue-name {
    display: none;
  }
}
@media (max-width: 540px) {
  .queue-cue {
    gap: 4px;
  }
  .queue-cue svg {
    display: none;
  }
}
.bar .queue-cue .cue-percent {
  display: none;
}
@media (max-width: 444px) {
  .bar .queue-cue .cue-percent {
    display: inline-flex;
  }
  .bar .queue-cue .cue-steps {
    display: none;
  }
}
</style>
