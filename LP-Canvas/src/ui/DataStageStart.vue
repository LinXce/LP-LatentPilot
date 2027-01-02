<script setup lang="ts">
import { computed, useId } from 'vue'
import { LockKeyhole } from '@lucide/vue'
import { tx } from '../i18n/core'
import { current, doc, edit, readonly, select } from '../flow/editor'
import { changeStageStart, stageBoundary } from '../flow/dataStages'
import { endEpoch, stageEndKey } from '../flow/dataStageUnits'
import type { Block } from '../flow/types'
import { notify } from '../client'

const props = defineProps<{ node: Block; compact?: boolean; prefix?: string }>()
const uid = useId()
const boundary = computed(() => stageBoundary(doc.value, props.node))
const epochs = computed(() => stageEndKey(props.node.params) === endEpoch)
const key = computed(() => (epochs.value ? 'data.start_epoch' : 'data.start_step'))
const id = computed(() => (props.compact ? uid : (props.prefix ?? '')) + 'in-' + key.value)
const label = computed(() => (epochs.value ? tx('开始轮次') : tx('开始步数')))
const hint = computed(() => {
  if (boundary.value.shared) return tx('共用阶段的起点由各自排布决定，请修改上一段终点。')
  if (!boundary.value.current) return tx('连接数据集排布后自动确定起点。')
  return boundary.value.previous ? tx('修改起点会同步调整上一段终点。') : tx('第一段固定从 1 开始。')
})
function commit(event: Event) {
  const input = event.target as HTMLInputElement
  try {
    if (!readonly.value) {
      const change = changeStageStart(doc.value, props.node, input.valueAsNumber)
      if (change) edit(change)
    }
  } catch (error) {
    notify(error)
  }
  input.value = String(boundary.value.start)
}
function finish(event: KeyboardEvent) {
  const input = event.target as HTMLInputElement
  if (event.key === 'Escape') input.value = String(boundary.value.start)
  input.blur()
}
</script>
<template>
  <div
    class="stage-start nodrag"
    :class="compact ? 'prop' : 'field'"
    :title="hint"
    :data-param="compact ? key : undefined"
    :data-parameter="compact ? undefined : key"
    @dblclick.stop
    @contextmenu.stop
  >
    <label :for="id">
      {{ label }}
      <LockKeyhole v-if="!boundary.editable" :size="12" aria-hidden="true" />
    </label>
    <input
      :key="id"
      :id="id"
      type="number"
      :value="boundary.start"
      :min="boundary.min"
      :max="boundary.max"
      step="1"
      :readonly="!boundary.editable || readonly"
      :aria-label="label"
      :title="hint"
      @focus="compact && current?.id !== node.id && select(node.id)"
      @change="commit"
      @keydown.enter.stop.prevent="finish"
      @keydown.esc.stop.prevent="finish"
    />
    <small v-if="!compact">{{ hint }}</small>
  </div>
</template>
<style scoped>
.stage-start label {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.stage-start.field {
  margin-bottom: 10px;
}
.stage-start small {
  color: var(--muted);
}
.stage-start input {
  min-width: 0;
  width: 100%;
  font-variant-numeric: tabular-nums;
}
.stage-start.prop {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  padding: 3px 6px;
  border: 1px solid var(--node-field-line);
  cursor: default;
  white-space: nowrap;
}
.stage-start.prop input {
  border: none;
  background: transparent;
  user-select: text;
  padding: 1px 2px;
  height: 25px;
  font: inherit;
  font-weight: 550;
  text-align: right;
  appearance: textfield;
}
.stage-start.prop input::-webkit-inner-spin-button {
  appearance: none;
}
.stage-start.prop:focus-within {
  border-color: var(--a);
  background: var(--surface);
  box-shadow: var(--focus-ring);
}
.stage-start input:read-only {
  color: var(--muted);
}
</style>
