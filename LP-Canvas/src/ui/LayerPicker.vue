<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed, ref, watch } from 'vue'
import { estimateBOFT, estimateLoRA, parseLayers, ranges } from '../flow/layers'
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
const selected = computed(() =>
  props.ids.length ? props.ids.filter((i) => layerIds.value.includes(i)) : layerIds.value,
)
const gesture = ref<{ pointer: number; from: number; to: number; add: boolean }>()
let anchor: number | undefined
watch([() => props.field, () => props.layout.depth, () => props.disabled], () => {
  anchor = undefined
  gesture.value = undefined
})
const active = computed(() => {
  const drag = gesture.value
  if (!drag) return selected.value
  const { from, to, add } = drag
  return layerIds.value.filter((id) =>
    id >= Math.min(from, to) && id <= Math.max(from, to) ? add : selected.value.includes(id),
  )
})
const invalid = computed(() => props.ids.length && selected.value.length !== props.ids.length)
const method = computed(() => props.field.split('.')[0])
const names = computed(() => {
  const presets = props.layout.targets
  const methodKey = method.value
  const preset = String(props.params[methodKey + '.targets'] ?? 'all')
  if (Object.hasOwn(presets, preset)) return presets[preset]
  const ids = props.params[methodKey + '.projections']
  return preset === 'custom' && Array.isArray(ids) ? ids.map(String) : []
})
const count = computed(() => {
  const p = props.params
  if (method.value === 'loha' && p['loha.rank'])
    return 2 * estimateLoRA(active.value.length, names.value, Number(p['loha.rank']), props.layout)
  if (method.value === 'boft' && p['components.adapter'] === 'boft')
    return estimateBOFT(
      active.value.length,
      names.value,
      Number(p['boft.block_size'] ?? 0),
      Number(p['boft.stages'] ?? 0),
      props.layout,
    )
  if (method.value !== 'lora' || !Object.hasOwn(p, 'lora.rank') || p['lora.groups']?.toString()) return
  const ranks = p['lora.block_ranks'] as number[] | undefined
  const units = active.value.reduce((n, i) => n + (ranks?.[i] || Number(p['lora.rank'])), 0)
  const magnitude = p['lora.dora']
    ? names.value.reduce((n, k) => n + (props.layout.sizes[k]?.[1] ?? 0), 0)
    : 0
  return estimateLoRA(1, names.value, units, props.layout) + magnitude * active.value.length
})
function begin(i: number, shift: boolean, pointer: number) {
  const from = shift && anchor != null ? anchor : i
  const add =
    shift && anchor != null && from !== i ? selected.value.includes(from) : !selected.value.includes(i)
  gesture.value = { pointer, from, to: i, add }
}
function start(e: PointerEvent, i: number) {
  if (props.disabled || !e.isPrimary || e.button || e.pointerType === 'touch') return
  const button = e.currentTarget as HTMLButtonElement
  button.setPointerCapture(e.pointerId)
  begin(i, e.shiftKey, e.pointerId)
}
function move(e: PointerEvent) {
  if (gesture.value?.pointer !== e.pointerId) return
  const target = document.elementFromPoint(e.clientX, e.clientY)?.closest<HTMLElement>('[data-layer]')
  if (target && (e.currentTarget as HTMLElement).contains(target))
    gesture.value.to = Number(target.dataset.layer)
}
function finish(e?: PointerEvent) {
  if (!gesture.value || (e && gesture.value.pointer !== e.pointerId)) return
  const ids = active.value
  anchor = gesture.value.to
  gesture.value = undefined
  choose(ids, true)
}
function click(e: MouseEvent, id: number) {
  // Mouse and pen already committed on pointerup. Keep keyboard clicks and
  // touch taps accessible without capturing touch scroll gestures.
  if (e.detail && (e as PointerEvent).pointerType !== 'touch') return
  begin(id, e.shiftKey, -1)
  finish()
}
function choose(ids: number[], keepAnchor = false) {
  if (props.disabled) return
  if (!keepAnchor) anchor = undefined
  if (!ids.length) {
    notify(tx('请保留至少一层。空列表在引擎中代表全部层。'))
    return
  }
  emit(
    'change',
    [...ids].sort((a, b) => a - b),
  )
}
function selectAll() {
  anchor = undefined
  emit('change', [])
}
function apply(e: Event) {
  anchor = undefined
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
      :placeholder="tx('全部层，例 0-5,12,20-{0}', layout.depth - 1)"
      :disabled="disabled"
      @change="apply"
    />
    <div class="layer-actions">
      <button :disabled="disabled" @click="selectAll">{{ tx('全选') }}</button>
      <button
        :disabled="disabled || active.length === layout.depth"
        @click="choose(layerIds.filter((i) => !active.includes(i)))"
      >
        {{ tx('反选') }}
      </button>
      <button v-if="layout.depth > 10" :disabled="disabled" @click="choose(layerIds.slice(10))">
        10–{{ layout.depth - 1 }}
      </button>
      <span>{{ tx('{0} / {1} 层', active.length, layout.depth) }}</span>
    </div>
    <p v-if="invalid" class="warning">
      {{ tx('当前底模只支持 0–{0} 层，请重新选择。', layout.depth - 1) }}
    </p>
    <div
      class="layer-grid"
      role="group"
      :aria-label="tx('训练层')"
      @pointermove="move"
      @pointerup="finish"
      @pointercancel="gesture = undefined"
      @lostpointercapture="gesture = undefined"
    >
      <button
        v-for="i in layerIds"
        :key="i"
        :data-layer="i"
        :aria-label="tx('第 {0} 层', i)"
        :aria-pressed="active.includes(i)"
        :disabled="disabled"
        @pointerdown="start($event, i)"
        @click="click($event, i)"
      >
        {{ i }}
      </button>
    </div>
    <span class="layer-tip" v-if="!disabled">{{ tx('拖动或按住 Shift 连选，单击可增减一层。') }}</span>
    <div
      v-if="!invalid && names.every((n) => layout.targets.all.includes(n))"
      class="layer-result"
      aria-live="polite"
    >
      {{ tx('{0} 个投影', active.length * names.length) }}
      <template v-if="count != null">{{ tx('· 这些投影约 {0} 个参数', count.toLocaleString()) }}</template>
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
  user-select: none;
  display: grid;
  grid-template-columns: repeat(7, minmax(0, 1fr));
  gap: 4px;
}
.layer-tip {
  color: var(--muted);
  font-size: 12px;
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
