<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, watch, ref, shallowRef, nextTick, onScopeDispose } from 'vue'
import { ArrowDownToLine, ChevronLeft, ChevronRight } from '@lucide/vue'
import { api } from '../http'
import { notify } from '../notifications'
import LogRow from './LogRow.vue'
import { locateEvent, takeJump } from './eventHistory'
import { logs, target } from './state'
import { logPageSize, type EventPage } from './protocol'
const page = shallowRef<EventPage>(),
  area = ref<HTMLElement>(),
  loading = shallowRef<AbortController>()
// Keep one frozen page while the live tail continues to advance. Either the
// stream or a page response may have seen the newest event first.
const rows = computed(() => page.value?.events ?? logs.value)
const first = computed(() => rows.value[0]?.seq ?? 0)
const last = computed(() => rows.value.at(-1)?.seq ?? 0)
const total = computed(() => Math.max(target.value?.seq ?? 0, page.value?.seq ?? 0, last.value))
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
    if (!data.events.length || (seq && !data.events.some((e) => e.seq === seq))) {
      notify(tx('找不到该条训练事件'))
      return
    }
    focus.value = seq
    page.value = data
    await nextTick()
    if (request === loading.value) {
      if (seq) area.value?.querySelector('.is-focus')?.scrollIntoView({ block: 'center' })
      else area.value?.scrollTo(0, 0)
    }
  } catch (e) {
    if (request === loading.value) notify(e)
  } finally {
    if (request === loading.value) loading.value = undefined
  }
}
function earlier() {
  if (first.value > 1) void loadPage('&before=' + first.value)
}
function later() {
  if (last.value && last.value < total.value) void loadPage('&after=' + last.value)
}
if (jump) void loadPage('&after=' + Math.max(0, jump.seq - Math.floor(logPageSize / 2)), jump.seq)
async function showLatest() {
  focus.value = undefined
  cancelPage()
  page.value = undefined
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
    if (!page.value && !focus.value && bottom) area.value?.scrollTo(0, area.value.scrollHeight)
  },
  { immediate: true },
)
</script>
<template>
  <div class="log-lines" ref="area">
    <div v-if="first && (page || first > 1)" class="log-nav">
      <button :disabled="!!loading || first <= 1" @click="earlier">
        <ChevronLeft :size="15" aria-hidden="true" />
        {{ tx('前 {0} 条', logPageSize) }}
      </button>
      <span>{{ first }}–{{ last }} / {{ total }}</span>
      <button :disabled="!!loading || last >= total" @click="later">
        {{ tx('后 {0} 条', logPageSize) }}
        <ChevronRight :size="15" aria-hidden="true" />
      </button>
      <button v-if="page || loading" @click="showLatest">
        <ArrowDownToLine :size="15" aria-hidden="true" />
        {{ tx('返回最新') }}
      </button>
    </div>
    <div v-if="!rows.length && !loading" class="tip">{{ tx('暂无日志，收到新事件后会在此显示。') }}</div>
    <LogRow
      v-for="row in rows"
      :key="row.seq"
      :row="row"
      :focused="focus === row.seq"
      @locate="locateEvent('指标', $event, jump?.metric)"
    />
    <p class="error task-error" v-if="!page && target?.error">{{ target.error }}</p>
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
  z-index: 1;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0 6px;
  justify-content: center;
  background: var(--surface);
  border-bottom: 1px solid var(--line);
}
.log-nav span {
  color: var(--sub);
  font: 12px var(--mono);
  white-space: nowrap;
}
.log-nav button {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  white-space: nowrap;
  font-size: 12px;
  padding: 4px 8px;
  color: var(--a);
}
</style>
