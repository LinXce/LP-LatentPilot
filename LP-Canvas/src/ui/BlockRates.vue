<script setup lang="ts">
import { tx, messageMap } from '../i18n/core.ts'
import { computed } from 'vue'
import { Plus, X } from '@lucide/vue'
import { nextRange, rateIssue, rates } from '../flow/blockRates'
import { clearRejection, rejectField, setField } from '../flow/fields'
import { findIssue } from '../flow/fieldIssues'
import type { Block, BlockRate, Value } from '../flow/types'
const props = defineProps<{ node: Block; field: string; value: Value; depth: number; disabled: boolean }>()
const rows = computed(() => rates(props.value))
const next = computed(() => nextRange(rows.value, props.depth))
const columns = ['start', 'end', 'ratio'] as const
const titles = messageMap({ start: '起始层', end: '结束层', ratio: '学习率倍率' })
const rejected = computed(() => findIssue(props.node.id, props.field))
function save(value: BlockRate[]) {
  if (props.disabled) return
  setField(props.node, props.field, value.length ? value : undefined)
}
function commit(event: Event, i: number, key: keyof BlockRate) {
  const el = event.target as HTMLInputElement
  const changed = rows.value.map((r, j) => (i === j ? { ...r, [key]: el.valueAsNumber } : r))
  const issue = rateIssue(changed, props.depth)
  if (issue) {
    rejectField(
      props.node,
      props.field,
      tx('第 {0} 个区间的{1}有误，{2}', i + 1, titles[key], issue),
      el.value,
      undefined,
      i + key,
    )
    return
  }
  save(changed)
}
function restore(event: KeyboardEvent, value: number) {
  const el = event.target as HTMLInputElement
  el.value = String(value)
  clearRejection(props.node, props.field)
}
</script>
<template>
  <div class="block-rates" tabindex="-1">
    <div v-if="rows.length" class="rate-row labels">
      <span v-for="k in columns" :key="k">{{ titles[k] }}</span>
    </div>
    <div v-for="(entry, i) in rows" :key="i" class="rate-row">
      <input
        v-for="k in columns"
        :key="k"
        type="number"
        :min="k === 'ratio' ? 0.000001 : 0"
        :max="k === 'ratio' ? 1000 : depth - 1"
        :step="k === 'ratio' ? 'any' : 1"
        :value="rejected?.rateCell === i + k ? rejected.input : entry[k]"
        :aria-label="tx('区间 {0} {1}', i + 1, titles[k])"
        :disabled="disabled"
        :aria-invalid="rejected?.rateCell === i + k"
        @keydown.esc.stop="restore($event, entry[k])"
        @keydown.enter.prevent="($event.target as HTMLInputElement).blur()"
        @change="commit($event, i, k)"
      />
      <button
        type="button"
        :disabled="disabled"
        :aria-label="tx('移除区间 {0}', i + 1)"
        @click="save(rows.filter((_, j) => i !== j))"
      >
        <X :size="14" />
      </button>
    </div>
    <div class="actions">
      <button v-if="next" type="button" :disabled="disabled" @click="save([...rows, next])">
        <Plus :size="14" />
        {{ tx('添加区间') }}
      </button>
      <small>
        {{ tx('{0} · 0–{1} 层', next ? tx('未指定层 × 1') : tx('缩短已有区间即可再添加'), depth - 1) }}
      </small>
    </div>
  </div>
</template>
<style scoped>
.block-rates {
  display: grid;
  width: 100%;
  gap: 5px;
  min-width: 0;
}
.rate-row {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr)) minmax(0, 1.35fr) 24px;
  gap: 4px;
  align-items: center;
}
.labels,
small {
  font-size: 11px;
  color: var(--muted);
}
.rate-row input {
  width: 100%;
  min-width: 0;
  padding-inline: 5px;
  font-variant-numeric: tabular-nums;
}
button,
.actions {
  display: flex;
  align-items: center;
  gap: 5px;
}
.actions {
  justify-content: space-between;
  flex-wrap: wrap;
}
button {
  padding: 4px;
  color: var(--a);
  border: 1px solid var(--accent-line);
  font-size: 12px;
}
button:hover {
  background: var(--active);
}
</style>
