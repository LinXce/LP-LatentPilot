<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { ChartNoAxesColumn, ChevronRight } from '@lucide/vue'
import { rankKey } from '../flow/rankBudget'
import { showRanks } from './rankEditor'
import type { Block } from '../flow/types'

const props = defineProps<{ node: Block; controlId: string; disabled: boolean }>()
const overrides = computed(
  () => (props.node.params[rankKey] as number[] | undefined)?.filter(Boolean) ?? [],
)
const rankRange = computed(() => {
  const min = Math.min(...overrides.value),
    max = Math.max(...overrides.value)
  return min === max ? String(min) : min + '–' + max
})
</script>
<template>
  <button
    class="outline rank-control"
    :id="controlId"
    aria-haspopup="dialog"
    @click="showRanks(node, disabled)"
  >
    <ChartNoAxesColumn :size="16" aria-hidden="true" />
    <span v-if="overrides.length">{{ tx('{0} 层已指定 · Rank {1}', overrides.length, rankRange) }}</span>
    <span v-else>{{ disabled ? tx('查看选层与参数量') : tx('按参数总量分配 Rank') }}</span>
    <ChevronRight :size="14" aria-hidden="true" />
  </button>
  <p class="rank-note" v-if="overrides.length && !disabled">
    {{ tx('分组和层级都未指定 Rank 时，才沿用全局值。重置本项可清除分层分配。') }}
  </p>
</template>
<style scoped>
.rank-control {
  display: flex;
  width: 100%;
  justify-content: flex-start;
  font-variant-numeric: tabular-nums;
  gap: 7px;
  padding: 7px 9px;
}
.rank-control span {
  flex: 1;
  text-align: left;
}
.rank-note {
  color: var(--muted);
  margin: 5px 0 0;
  font-size: 12px;
  line-height: 1.55;
}
</style>
