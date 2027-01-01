<script setup lang="ts">
import { computed, watch, ref, shallowRef, nextTick } from 'vue'
import { api, notify } from '../client'
import { logs, target } from './state'
import type { EventRow, EventPage } from './protocol'
import { eventText, jobSummary, memorySummary } from './logs'
import { operatorReport } from './operatorEvents'
const previous = shallowRef<EventRow[]>(),
  area = ref<HTMLElement>(),
  loading = ref(false)
const rows = computed(() => previous.value || logs.value)
const displayRows = computed(() =>
  rows.value.map((e) => {
    const operator = operatorReport(e)
    return { e, summary: operator?.title ?? jobSummary(e) ?? memorySummary(e), lines: operator?.lines }
  }),
)
async function earlier() {
  if (!target.value) return
  const id = target.value.id
  loading.value = true
  try {
    const data = await api<EventPage>('/runs/' + id + '/events?limit=120&before=' + rows.value[0].seq)
    if (id === target.value?.id) {
      previous.value = data.events
      await nextTick()
      area.value?.scrollTo(0, 0)
    }
  } catch (e) {
    notify(e)
  } finally {
    loading.value = false
  }
}
async function showLatest() {
  previous.value = undefined
  await nextTick()
  area.value?.scrollTo(0, area.value.scrollHeight)
}
watch(() => target.value?.id, showLatest)
watch(
  rows,
  async () => {
    const el = area.value
    const bottom = !el || el.scrollHeight - el.scrollTop - el.clientHeight < 50
    await nextTick()
    if (!previous.value && bottom) area.value?.scrollTo(0, area.value.scrollHeight)
  },
  { immediate: true },
)
</script>
<template>
  <div class="log-lines" ref="area">
    <div class="log-nav">
      <button v-if="rows[0]?.seq > 1" :disabled="loading" @click="earlier">前 120 条</button>
      <button v-if="previous" @click="showLatest">返回最新</button>
    </div>
    <div v-if="!rows.length && !loading" class="tip">暂无日志，收到新事件后会在此显示。</div>
    <div v-for="{ e, summary, lines } in displayRows" :key="e.seq" class="log-line" :data-event="e.event">
      <small>{{ e.seq }}</small>
      <time>{{ new Date(e.time * 1000).toLocaleTimeString('zh-CN', { hour12: false }) }}</time>
      <details v-if="summary">
        <summary>{{ summary }}</summary>
        <template v-if="lines?.length">
          <ul class="operator-lines">
            <li v-for="line in lines" :key="line">{{ line }}</li>
          </ul>
          <details class="raw-event">
            <summary>原始记录</summary>
            <span>{{ eventText(e) }}</span>
          </details>
        </template>
        <span v-else>{{ eventText(e) }}</span>
      </details>
      <span v-else>{{ eventText(e) }}</span>
    </div>
    <p class="error task-error" v-if="!previous && target?.error">{{ target.error }}</p>
  </div>
</template>
<style scoped>
.task-error {
  font-size: 13px;
  overflow-wrap: anywhere;
  user-select: text;
}
.log-lines {
  position: relative;
  overflow: auto;
  min-height: 0;
  flex: 1;
}
.log-nav {
  position: sticky;
  top: 0;
  display: flex;
  gap: 8px;
  justify-content: center;
  background: var(--panel);
}
.log-nav button {
  font-size: 12px;
  padding: 4px 8px;
  color: var(--a);
}
.log-line {
  padding: 4px 3px;
  display: grid;
  grid-template-columns: 40px 68px 1fr;
  gap: 9px;
  overflow-wrap: anywhere;
  font: 12px/1.7 var(--mono);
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
