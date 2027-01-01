<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import type { Timeline } from '../flow/tuning'

const props = defineProps<{ value: Timeline; compare?: Timeline }>()
const segments = computed(
  () =>
    [
      [tx('准备与读取'), ['prepare', 'data']],
      [tx('前向'), ['forward']],
      [tx('反向'), ['backward']],
      [tx('优化器'), ['clip', 'optimizer', 'paged_update']],
      [tx('EMA 与收尾'), ['ema', 'finish']],
    ] as const,
)
function total(t: Timeline, keys: readonly string[]) {
  return keys.reduce((sum, k) => sum + (t.mean_ms[k] ?? 0), 0)
}
const rows = computed(() =>
  segments.value
    .map(([label, keys]) => {
      const ms = total(props.value, keys)
      const before = props.compare && total(props.compare, keys)
      return { label, ms, delta: before == null ? undefined : ms - before }
    })
    .filter((r) => r.ms > 0 || r.delta),
)
const longest = computed(() => Math.max(0.001, ...rows.value.map((r) => r.ms)))
</script>
<template>
  <div class="breakdown" v-if="value.updates && !value.truncated">
    <strong>{{ tx('单步耗时') }}</strong>
    <small>
      {{
        tx(
          '{0} · {1} 次更新均值{2}',
          value.clock === 'cuda' ? tx('GPU 主计算流') : 'CPU',
          value.updates,
          compare ? tx(' · 末列为相对首组的变化') : '',
        )
      }}
    </small>
    <div v-for="row in rows" :key="row.label" class="phase-row">
      <span>{{ row.label }}</span>
      <div class="timing-bar"><i :style="{ width: (100 * row.ms) / longest + '%' }" /></div>
      <b>{{ row.ms.toFixed(2) }} ms</b>
      <span v-if="row.delta != null" class="delta">
        {{ row.delta >= 0.005 ? '+' : '' }}{{ Math.abs(row.delta) < 0.005 ? '0.00' : row.delta.toFixed(2) }}
      </span>
    </div>
    <small>
      {{ tx('读取含等待数据的时间。异步传输可与计算重叠，不额外叠加。多分桶按实测更新平均。') }}
    </small>
  </div>
  <p v-else>{{ tx('计时窗口不完整，本次只显示整步速度。') }}</p>
</template>
<style scoped>
.breakdown {
  border-block: 1px solid var(--line);
  padding: 10px 0;
  margin-block: 10px;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
small {
  color: var(--muted);
  display: block;
  font-size: 12px;
  margin-block: 4px;
}
.phase-row {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 3px 0;
}
.phase-row span:first-child {
  width: 72px;
}
.timing-bar {
  flex: 1;
  height: 6px;
  background: var(--line);
}
.timing-bar i {
  display: block;
  background: var(--a);
  height: 100%;
}
b,
.delta {
  min-width: 70px;
  text-align: right;
}
.delta {
  color: var(--muted);
}
@media (max-width: 480px) {
  .phase-row {
    font-size: 11px;
    gap: 4px;
  }
  .delta {
    min-width: 48px;
  }
  .phase-row span:first-child {
    width: 60px;
  }
}
</style>
