<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { diagnosis } from './diagnosis'
const props = defineProps<{ stats: Record<string, number> }>()
const diagnostic = computed(() => diagnosis(props.stats))
</script>
<template>
  <section v-if="diagnostic" class="diagnostic step-diagnosis" :aria-label="tx('训练耗时诊断')">
    <strong>
      {{ tx('单步耗时 · {0} · {1} 步均值', stats.profile_cuda ? 'CUDA' : 'CPU', stats.profile_updates) }}
    </strong>
    <div class="stage-cost" v-for="r in diagnostic.rows" :key="r.key">
      <span>{{ r.label }}</span>
      <div><i :style="{ width: r.percent + '%' }"></i></div>
      <b>{{ r.ms.toFixed(2) }} ms</b>
      <small>{{ r.percent.toFixed(1) }}%</small>
    </div>
    <p>{{ diagnostic.tip }}</p>
    <p v-if="stats.profile_cuda">
      {{ tx('按主计算流计时，包含等待。异步传输与计算重叠的部分只计一次。') }}
    </p>
  </section>
</template>
<style scoped>
.step-diagnosis {
  padding: 14px;
  background: var(--panel);
  border-radius: var(--radius-menu);
  color: var(--muted);
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}
.step-diagnosis strong {
  color: var(--fg);
  font-size: 13px;
}
.stage-cost {
  display: grid;
  grid-template-columns: 72px minmax(20px, 1fr) auto 48px;
  align-items: center;
  gap: 7px;
  margin-top: 8px;
}
.stage-cost div {
  background: var(--raised);
  border-radius: var(--radius-xs);
}
.stage-cost i {
  display: block;
  height: 6px;
  background: var(--a);
  border-radius: inherit;
}
.stage-cost:not(:first-of-type) i {
  opacity: 0.55;
}
.stage-cost b {
  min-width: 72px;
  text-align: right;
  color: var(--fg);
  font-weight: 500;
}
.stage-cost small {
  text-align: right;
}
p {
  line-height: 1.6;
  margin: 6px 0 0;
}
</style>
