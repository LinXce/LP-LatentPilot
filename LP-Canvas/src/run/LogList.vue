<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, watch, ref, shallowRef, nextTick, onScopeDispose } from 'vue'
import { api } from '../http'
import { notify } from '../notifications'
import LogRow from './LogRow.vue'
import { locateEvent, takeJump } from './eventHistory'
import { logs, target } from './state'
import { logPageSize, type EventRow, type EventPage } from './protocol'
const previous = shallowRef<EventRow[]>(),
  area = ref<HTMLElement>(),
  loading = shallowRef<AbortController>()
const rows = computed(() => previous.value || logs.value)
const jump = takeJump(target.value?.id ?? '')
const focus = ref(jump?.seq)
function cancelPage() {
  loading.value?.abort()
  loading.value = undefined
}
onScopeDispose(cancelPage)
async function loadPage(cursor: string, seq?: number) {
  if (!target.value || loading.value || !rows.value.length) return
  const id = target.value.id
  const request = (loading.value = new AbortController())
  try {
    const path = '/runs/' + id + '/events?limit=' + logPageSize + cursor + '&compact=true'
    const signal = AbortSignal.any([request.signal, AbortSignal.timeout(15000)])
    const data = await api<EventPage>(path, undefined, true, signal)
    if (request !== loading.value || id !== target.value?.id) return
    if (seq && !data.events.some((e) => e.seq === seq)) {
      focus.value = undefined
      notify(tx('找不到该条训练事件'))
      return
    }
    focus.value = seq
    previous.value = data.events
    await nextTick()
    if (request === loading.value) {
      if (seq) area.value?.querySelector('.is-focus')?.scrollIntoView({ block: 'center' })
      else area.value?.scrollTo(0, 0)
    }
  } catch (e) {
    if (request === loading.value) {
      focus.value = undefined
      notify(e)
    }
  } finally {
    if (request === loading.value) loading.value = undefined
  }
}
function earlier() {
  if (rows.value.length) void loadPage('&before=' + rows.value[0].seq)
}
if (jump) void loadPage('&after=' + Math.max(0, jump.seq - Math.floor(logPageSize / 2)), jump.seq)
async function showLatest() {
  focus.value = undefined
  cancelPage()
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
    if (!previous.value && !focus.value && bottom) area.value?.scrollTo(0, area.value.scrollHeight)
  },
  { immediate: true },
)
</script>
<template>
  <div class="log-lines" ref="area">
    <div class="log-nav">
      <button v-if="rows[0]?.seq > 1" :disabled="!!loading" @click="earlier">
        {{ tx('前 {0} 条', logPageSize) }}
      </button>
      <button v-if="previous" @click="showLatest">{{ tx('返回最新') }}</button>
    </div>
    <div v-if="!rows.length && !loading" class="tip">{{ tx('暂无日志，收到新事件后会在此显示。') }}</div>
    <LogRow
      v-for="row in rows"
      :key="row.seq"
      :row="row"
      :focused="focus === row.seq"
      @locate="locateEvent('指标', $event, jump?.metric)"
    />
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
  background: var(--surface);
  border-bottom: 1px solid var(--line);
}
.log-nav button {
  font-size: 12px;
  padding: 4px 8px;
  color: var(--a);
}
</style>
