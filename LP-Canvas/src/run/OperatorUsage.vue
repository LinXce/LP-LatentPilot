<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { executionDiagnosis } from './diagnosis'

const props = defineProps<{ stats: Record<string, number> }>()
const detail = computed(() => executionDiagnosis(props.stats))
</script>
<template>
  <details v-if="detail" class="operator-usage inset-panel">
    <summary>
      {{ tx('算子执行') }}
      <template v-if="detail.rows.length">{{ tx('· {0} 项', detail.rows.length) }}</template>
      <template v-if="detail.backends.length">
        {{ tx('· 注意力 {0}', detail.backends.join(' / ')) }}
      </template>
    </summary>
    <table v-if="detail.rows.length" :aria-label="tx('实际算子调用次数')">
      <thead>
        <tr>
          <th scope="col">{{ tx('算子') }}</th>
          <th scope="col">{{ tx('命中 / 尝试') }}</th>
          <th scope="col">{{ tx('回退') }}</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in detail.rows" :key="row.key">
          <th scope="row">{{ row.label }}</th>
          <td>{{ row.used }} / {{ row.calls }}</td>
          <td>{{ row.fallback }}</td>
        </tr>
      </tbody>
    </table>
    <p v-if="detail.fused">{{ tx('LoKr 残差融合 {0} 次', detail.fused) }}</p>
    <p v-if="detail.initial.length">{{ tx('初始安排 · {0}', detail.initial.join(' · ')) }}</p>
    <p v-if="detail.prefetchMemory">
      {{ tx('权重预取预计使用 {0} 系统内存，仅计预取缓冲区。', detail.prefetchMemory) }}
    </p>
    <p v-if="detail.mismatch">
      {{ tx('其中 {0} 次因数值校验未通过，已沿用原计算路径。', detail.mismatch) }}
    </p>
    <p v-if="detail.rows.length">
      {{ tx('按实际调用计数。形状不合适等情况会自动回退。命中次数不代表提速幅度。') }}
    </p>
    <p v-if="detail.backends.length">
      {{ tx('注意力后端取自抽样，实际选择可能随分辨率和文本长度变化。') }}
    </p>
  </details>
</template>
<style scoped>
.operator-usage {
  min-width: 0;
  margin: 8px 0;
  padding: 8px 12px;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  color: var(--fg);
  background: var(--panel);
  overflow-wrap: anywhere;
}
summary {
  cursor: pointer;
  color: var(--a);
}
table {
  margin: 6px 0 0;
  width: 100%;
  border-collapse: collapse;
  text-align: right;
}
th,
td {
  font-weight: 400;
  border-bottom: 1px solid var(--line);
  padding: 4px;
}
th:first-child {
  text-align: left;
}
thead {
  color: var(--muted);
}
p {
  margin: 5px 0 0;
  color: var(--muted);
}
</style>
