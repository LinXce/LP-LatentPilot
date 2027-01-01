<script setup lang="ts">
import { computed } from 'vue'
import { estimateLoRA, layerIds, parseLayers, presets, ranges } from '../flow/layers'
import { notify } from '../client'
import type { Params } from '../flow/types'
const props = defineProps<{ field: string; ids: number[]; params: Params; disabled: boolean }>()
const emit = defineEmits<{ change: [ids: number[]] }>()
const active = computed(() => (props.ids.length ? props.ids : layerIds))
const method = computed(() => props.field.split('.')[0])
const names = computed(() => {
  const methodKey = method.value
  const preset = String(props.params[methodKey + '.targets'] ?? 'all')
  if (Object.hasOwn(presets, preset)) return presets[preset]
  const ids = props.params[methodKey + '.projections']
  return preset === 'custom' && Array.isArray(ids) ? ids.map(String) : []
})
function choose(ids: number[]) {
  if (!ids.length) {
    notify('请保留至少一层。空列表在引擎中代表全部层。')
    return
  }
  emit(
    'change',
    [...ids].sort((a, b) => a - b),
  )
}
function apply(e: Event) {
  const input = e.target as HTMLInputElement
  try {
    const ids = parseLayers(input.value)
    emit('change', ids)
    input.value = ranges(ids)
  } catch (error) {
    input.value = ranges(props.ids)
    notify(error)
  }
}
</script>
<template>
  <div class="layer-choice">
    <input
      :id="'in-' + field"
      :value="ranges(ids)"
      placeholder="全部层，例 0-5,12,20-41"
      :disabled="disabled"
      @change="apply"
    />
    <div class="layer-actions">
      <button :disabled="disabled" @click="emit('change', [])">全选</button>
      <button
        :disabled="disabled || active.length === 42"
        @click="choose(layerIds.filter((i) => !active.includes(i)))"
      >
        反选
      </button>
      <button :disabled="disabled" @click="choose(layerIds.slice(10))">10–41</button>
      <span>{{ active.length }} / 42 层</span>
    </div>
    <div class="layer-grid" role="group" aria-label="训练层">
      <button
        v-for="i in layerIds"
        :key="i"
        :aria-label="'第 ' + i + ' 层'"
        :aria-pressed="active.includes(i)"
        :disabled="disabled"
        @click="choose(active.includes(i) ? active.filter((x) => x !== i) : [...active, i])"
      >
        {{ i }}
      </button>
    </div>
    <div class="layer-result" aria-live="polite">
      {{ active.length * names.length }} 个投影
      <template
        v-if="method === 'lora' && Object.hasOwn(params, 'lora.rank') && !params['lora.groups']?.toString()"
      >
        · 约
        {{ estimateLoRA(active.length, names, Number(params['lora.rank'] ?? 16)).toLocaleString() }} 个参数
      </template>
    </div>
  </div>
</template>
<style scoped>
.layer-choice {
  display: grid;
  gap: 7px;
  min-width: 0;
  font-variant-numeric: tabular-nums;
}
.layer-grid {
  display: grid;
  grid-template-columns: repeat(7, minmax(0, 1fr));
  gap: 4px;
}
.layer-choice button {
  border: 1px solid var(--border);
  font-size: 12px;
  padding: 2px 4px;
  min-height: 27px;
  justify-content: center;
}
.layer-grid button[aria-pressed='true'] {
  color: var(--a);
  background: color-mix(in srgb, var(--a) 12%, transparent);
  border-color: color-mix(in srgb, var(--a) 54%, transparent);
  font-weight: 700;
}
.layer-actions {
  display: flex;
  align-items: center;
  gap: 4px;
  flex-wrap: wrap;
  font-size: 12px;
}
.layer-actions span {
  margin-left: auto;
}
.layer-result {
  font-size: 12px;
  line-height: 1.5;
}
</style>
