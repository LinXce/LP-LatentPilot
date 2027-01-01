<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, useId } from 'vue'
import { snapshot, notify } from '../client'
import { doc, edit, readonly } from '../flow/editor'
import type { Block } from '../flow/types'
import { vramState, applyVram, tiers, tierIds } from '../flow/vramPresets'
import ParamSelect from './ParamSelect.vue'

const props = defineProps<{ node: Block; compact?: boolean }>()
defineEmits<{ focus: [] }>()
const id = useId()
const state = computed(() => vramState(doc.value, props.node, snapshot.value))
const hint = computed(() => {
  const info = state.value
  if (!info) return ''
  if (info.blocked) return info.blocked
  const ema = info.ema.size ? tx(' 8、4 GB 用 CPU 更新 EMA，其余档用训练设备。') : ''
  return tx('选档会调整预算、卸载和缓存，开启 VAE 分块。保留手动设置的梯度重算。{0}', ema)
})
function change(event: Event) {
  const select = event.target as HTMLSelectElement
  const w = doc.value
  if (!readonly.value) {
    const nodes = applyVram(w, props.node, snapshot.value, select.value)
    if (nodes !== w.nodes) {
      edit({ nodes })
      return
    }
    if (state.value?.blocked) notify(state.value.blocked)
  }
  select.value = state.value?.choice ?? 'auto'
}
</script>
<template>
  <div v-if="state" class="vram-picker" :class="{ compact }" :title="hint">
    <label :for="id">{{ tx('显存档位') }}</label>
    <ParamSelect
      :id="id"
      class="vram-select"
      :aria-label="compact ? tx('显存档位 · 节点内编辑') : tx('显存档位')"
      :value="state.choice"
      :disabled="readonly || !!state.blocked"
      @focus="$emit('focus')"
      @change="change"
    >
      <option value="auto">{{ compact ? tx('自动') : tx('自动 · 预算跟随可用显存') }}</option>
      <option
        v-for="tier in tierIds"
        :key="tier"
        :value="tier"
        :disabled="tier === 'g4' && state.compactBlocked"
        :title="tx('预算 {0} GiB', tiers[tier].budget)"
      >
        {{ tiers[tier].label }}{{ compact ? '' : tx(' · 预算 {0} GiB', tiers[tier].budget) }}
      </option>
      <option v-if="state.choice === 'custom'" value="custom" disabled>{{ tx('自定义') }}</option>
      <option v-if="state.canRestore" value="restore">{{ tx('恢复原设置') }}</option>
    </ParamSelect>
    <p v-if="!compact" class="detail">
      {{
        state.blocked ||
        (state.compactBlocked
          ? tx('4 GB 档需要将梯度重算设为自动或开启。')
          : state.ema.size
            ? tx('同步调整卸载、缓存和 EMA 设备。')
            : tx('同步调整卸载、缓存和 VAE 分块。'))
      }}
    </p>
  </div>
</template>
<style scoped>
.vram-picker {
  display: grid;
  gap: 6px;
  margin-bottom: 12px;
  min-width: 0;
}
.vram-select {
  width: 100%;
}
.vram-picker.compact {
  display: flex;
  flex: none;
  gap: 3px;
  align-items: center;
  margin: 0;
  color: var(--muted);
}
.compact .vram-select {
  width: 70px;
  min-width: 0;
  height: 25px;
  padding: 1px 2px;
  font: inherit;
  font-weight: 550;
  color: var(--fg);
  background: var(--surface);
  border: 1px solid transparent;
}
.compact .vram-select:is(:focus, :hover) {
  border-color: var(--a);
}
.vram-picker .detail {
  margin: 0;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.55;
}
</style>
