<script setup lang="ts">
import { computed } from 'vue'
import { estimateLoRA, parseLayers, ranges } from '../flow/layers'
import { notify } from '../notifications'
import type { Params, ProjectionSchema } from '../flow/types'
const props = defineProps<{
  layout: ProjectionSchema
  field: string
  controlId?: string
  ids: number[]
  params: Params
  disabled: boolean
}>()
const emit = defineEmits<{ change: [ids: number[]] }>()
const layerIds = computed(() => Array.from({ length: props.layout.depth }, (_, i) => i))
const active = computed(() =>
  props.ids.length ? props.ids.filter((i) => layerIds.value.includes(i)) : layerIds.value,
)
const invalid = computed(() => props.ids.length && active.value.length !== props.ids.length)
const method = computed(() => props.field.split('.')[0])
const names = computed(() => {
  const presets = props.layout.targets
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
    const ids = parseLayers(input.value, props.layout.depth)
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
      :id="controlId || 'in-' + field"
      :value="ranges(ids)"
      :placeholder="'全部层，例 0-5,12,20-' + (layout.depth - 1)"
      :disabled="disabled"
      @change="apply"
    />
    <div class="layer-actions">
      <button :disabled="disabled" @click="emit('change', [])">全选</button>
      <button
        :disabled="disabled || active.length === layout.depth"
        @click="choose(layerIds.filter((i) => !active.includes(i)))"
      >
        反选
      </button>
      <button v-if="layout.depth > 10" :disabled="disabled" @click="choose(layerIds.slice(10))">
        10–{{ layout.depth - 1 }}
      </button>
      <span>{{ active.length }} / {{ layout.depth }} 层</span>
    </div>
    <p v-if="invalid" class="warning">当前底模只支持 0–{{ layout.depth - 1 }} 层，请重新选择。</p>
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
    <div
      v-if="!invalid && names.every((n) => layout.targets.all.includes(n))"
      class="layer-result"
      aria-live="polite"
    >
      {{ active.length * names.length }} 个投影
      <template
        v-if="method === 'lora' && Object.hasOwn(params, 'lora.rank') && !params['lora.groups']?.toString()"
      >
        · 约
        {{ estimateLoRA(active.length, names, Number(params['lora.rank']), layout).toLocaleString() }}
        个参数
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
