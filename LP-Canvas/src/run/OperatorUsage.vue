<script setup lang="ts">
import { computed } from 'vue'
import { executionDiagnosis } from './diagnosis'

const props = defineProps<{ stats: Record<string, number> }>()
const detail = computed(() => executionDiagnosis(props.stats))
</script>
<template>
  <details v-if="detail" class="operator-usage inset-panel">
    <summary>
      算子执行
      <template v-if="detail.rows.length">· {{ detail.rows.length }} 项</template>
      <template v-if="detail.backends.length">· 注意力 {{ detail.backends.join(' / ') }}</template>
    </summary>
    <table v-if="detail.rows.length" aria-label="实际算子调用次数">
      <thead>
        <tr>
          <th scope="col">算子</th>
          <th scope="col">命中 / 尝试</th>
          <th scope="col">回退</th>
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
    <p v-if="detail.fused">LoKr 残差融合 {{ detail.fused }} 次</p>
    <p v-if="detail.initial.length">初始安排 · {{ detail.initial.join(' · ') }}</p>
    <p v-if="detail.prefetchMemory">
      权重预取预计使用 {{ detail.prefetchMemory }} 系统内存，仅计预取缓冲区。
    </p>
    <p v-if="detail.mismatch">其中 {{ detail.mismatch }} 次因数值校验未通过，已沿用原计算路径。</p>
    <p v-if="detail.rows.length">按实际调用计数。形状不合适等情况会自动回退。命中次数不代表提速幅度。</p>
    <p v-if="detail.backends.length">注意力后端取自抽样，实际选择可能随分辨率和文本长度变化。</p>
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
