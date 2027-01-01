<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { Activity, Cpu, MemoryStick, X } from '@lucide/vue'
import { api, online, snapshot } from '../client'
import { activeCount } from '../run/state'
import { watchVisibility } from '../visibility'
import { dismissOutside } from './menuDismiss'

import { deviceSnapshot as sample, hostConstraint, type Memory } from './deviceSnapshot'
const hostNotice = computed(() => hostConstraint(sample.value?.memory))
const root = ref<HTMLElement>()
const trigger = ref<HTMLButtonElement>()
const visible = ref(false)
const open = ref(false)
const supported = computed(
  () => online.value && snapshot.value.capabilities.features.includes('device_monitor'),
)
const gpu = computed(() => sample.value?.gpus[0])
const rate = computed(() => (open.value || activeCount.value ? 2500 : 10000))
function gib(bytes: number) {
  return (bytes / 2 ** 30).toFixed(1)
}
function size(memory: Memory) {
  return gib(memory.used) + ' / ' + gib(memory.total) + ' GiB'
}
function close() {
  open.value = false
  trigger.value?.focus({ preventScroll: true })
}
watch(open, (shown, _, cleanup) => {
  if (shown) cleanup(dismissOutside(root, () => (open.value = false)))
})
onBeforeUnmount(watchVisibility((shown) => (visible.value = shown)))
watch(
  [supported, visible, rate],
  ([enabled, shown, delay], _, cleanup) => {
    if (!enabled || !shown) {
      open.value = false
      sample.value = undefined
      return
    }
    let timer: number
    const stop = new AbortController()
    cleanup(() => {
      stop.abort()
      clearTimeout(timer)
    })
    async function poll() {
      try {
        const data = await api<NonNullable<typeof sample.value>>(
          '/devices',
          undefined,
          true,
          AbortSignal.any([stop.signal, AbortSignal.timeout(5000)]),
        )
        if (!stop.signal.aborted) sample.value = data
      } catch {
        if (!stop.signal.aborted) sample.value = undefined
      }
      if (!stop.signal.aborted) timer = window.setTimeout(poll, delay)
    }
    void poll()
  },
  { immediate: true },
)
</script>
<template>
  <div v-if="supported" class="device-summary" ref="root" @keydown.esc.stop.prevent="close">
    <button
      ref="trigger"
      :aria-label="tx('设备监控')"
      aria-haspopup="dialog"
      :aria-expanded="open"
      :title="tx('设备监控 · 查看整机显存、功耗和内存')"
      @click="open = !open"
    >
      <Activity :size="15" />
      <span v-if="gpu?.memory">{{ tx('显存 {0} GiB', gib(gpu.memory.used)) }}</span>
      <span v-if="gpu?.watts != null" class="power">{{ Math.round(gpu.watts) }} W</span>
      <span v-if="sample?.memory" class="ram">
        {{ tx('内存 {0}%', Math.round((sample.memory.used / sample.memory.total) * 100)) }}
      </span>
    </button>
    <section v-if="open" class="device-pop" role="dialog" :aria-label="tx('设备监控')">
      <header>
        {{ tx('设备监控') }}
        <button :aria-label="tx('关闭设备监控')" @click="close"><X :size="15" /></button>
      </header>
      <template v-if="sample">
        <article v-for="card in sample.gpus" :key="card.index">
          <strong>
            <Cpu :size="15" />
            GPU {{ card.index }} · {{ card.name || tx('显卡') }}
          </strong>
          <div>
            {{ tx('显存') }}
            <b>{{ card.memory ? size(card.memory) : '—' }}</b>
          </div>
          <progress
            v-if="card.memory"
            :value="card.memory.used"
            :max="card.memory.total"
            :aria-label="tx('GPU {0} 显存', card.index)"
          />
          <div>
            {{ tx('负载') }}
            <b>{{ card.utilization ?? '—' }} %</b>
            {{ tx('功耗') }}
            <b>{{ card.watts ?? '—' }} W</b>
            {{ tx('温度') }}
            <b>{{ card.temperature ?? '—' }} °C</b>
          </div>
        </article>
        <p v-if="!sample.gpus.length">{{ tx('未读取到支持监控的 NVIDIA 显卡。') }}</p>
        <article>
          <strong>
            <MemoryStick :size="15" />
            {{ tx('系统内存') }}
            <b>{{ sample.memory ? size(sample.memory) : '—' }}</b>
          </strong>
          <progress
            v-if="sample.memory"
            :value="sample.memory.used"
            :max="sample.memory.total"
            :aria-label="tx('系统内存')"
          />
          <p v-if="hostNotice" class="host-limit">{{ hostNotice }}</p>
        </article>
        <p>{{ tx('显示整台设备的占用，包含其他程序。缺失读数以 — 显示。') }}</p>
      </template>
      <p v-else>{{ tx('暂未读到设备信息，正在重试。') }}</p>
    </section>
  </div>
</template>
<style scoped>
.device-summary > button {
  gap: 10px;
  height: 28px;
  padding: 0 3px;
  font-size: 12px;
  color: var(--sub);
  white-space: nowrap;
}
.device-summary > button:is([aria-expanded='true'], :hover) {
  background: var(--raised);
  color: var(--a);
}
.device-pop {
  position: absolute;
  width: min(335px, calc(100% - 12px));
  right: 6px;
  bottom: calc(100% + 5px);
  padding: 16px;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius-menu);
  box-shadow: var(--shadow-pop);
  max-height: min(520px, 76vh);
  overflow: auto;
  animation: veil 0.14s ease;
}
header,
strong,
article div {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
header {
  font-size: 14px;
  color: var(--fg);
  font-weight: 600;
}
header button,
strong b {
  margin-left: auto;
}
article {
  padding: 10px 0;
  display: grid;
  gap: 8px;
  border-top: 1px solid var(--line);
  margin-top: 6px;
}
article div {
  justify-content: space-between;
}
b,
strong {
  font-weight: 550;
  color: var(--fg);
}
progress {
  accent-color: var(--a);
  width: 100%;
  height: 7px;
}
p {
  margin: 4px 0 0;
  line-height: 1.7;
}
.host-limit {
  color: var(--warn);
  white-space: normal;
  overflow-wrap: anywhere;
}
@container status (max-width: 1160px) {
  .device-summary .ram {
    display: none;
  }
}
@container status (max-width: 1000px) {
  .device-summary .power {
    display: none;
  }
}
@container status (max-width: 880px) {
  .device-summary button span {
    display: none;
  }
}
</style>
