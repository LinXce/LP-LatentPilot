<script setup lang="ts">
import { computed } from 'vue'
import { updateRate } from './protocol'
const props = defineProps<{ stats: Record<string, number> }>()
const phases = [
  ['setup_seconds', '加载与初始化'],
  ['update_seconds', '参数更新'],
  ['validation_seconds', '验证'],
  ['preview_seconds', '采样'],
  ['save_seconds', '保存'],
]
const rows = computed(() =>
  phases
    .filter(([k]) => props.stats[k] > 0)
    .map(([k, label]) => ({
      label,
      seconds: props.stats[k],
      fraction: Math.min(100, (100 * props.stats[k]) / props.stats.seconds),
    })),
)
const rate = computed(() => updateRate(props.stats))
const seconds = (n: number) => (n > 0 && n < 0.01 ? '<0.01' : n.toFixed(2)) + ' 秒'
</script>
<template>
  <details class="performance" v-if="stats.seconds > 0 && rows.length">
    <summary>
      训练阶段 {{ seconds(stats.seconds) }}
      <template v-if="rate">· 更新均速 {{ rate }}</template>
      <template v-if="stats.offloaded">· 卸载 {{ stats.offloaded }} 层</template>
    </summary>
    <div class="phase" v-for="r in rows" :key="r.label">
      <span>{{ r.label }}</span>
      <div><i :style="{ width: r.fraction + '%' }"></i></div>
      <b>{{ seconds(r.seconds) }}</b>
    </div>
    <p>
      <template v-if="stats.updated != null">本次更新 {{ stats.updated }} 步。</template>
      均速仅按更新耗时计算。训练阶段含加载和初始化，排队与数据预处理发生在此之前。
    </p>
    <p v-if="stats.peak_reserved_mib">
      显存分配器预留峰值 {{ (stats.peak_reserved_mib / 1024).toFixed(2) }} GiB，已包含分配给张量的显存。
    </p>
    <p v-if="stats.peak_process_mib">
      训练进程内存峰值
      {{ (stats.peak_process_mib / 1024).toFixed(2) }} GiB，包含驻留在系统内存中的文件映射和缓存。
    </p>
  </details>
</template>
<style scoped>
.performance {
  font-size: 12px;
  border-top: 1px solid var(--line);
  padding: 6px 0;
}
summary {
  cursor: pointer;
  color: var(--a);
}
.phase {
  display: grid;
  margin-top: 7px;
  grid-template-columns: 92px minmax(24px, 1fr) minmax(78px, auto);
  gap: 8px;
  align-items: center;
}
.phase div {
  background: var(--raised);
}
.phase i {
  display: block;
  height: 5px;
  background: var(--a);
}
.phase b {
  color: var(--fg);
  text-align: right;
  font-weight: 500;
}
p {
  margin: 6px 0 0;
}
</style>
