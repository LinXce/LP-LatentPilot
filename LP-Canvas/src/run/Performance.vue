<script setup lang="ts">
import { computed } from 'vue'
import { bytes } from '../format'
import { cacheDiagnosis, diagnosis } from './diagnosis'
import OperatorUsage from './OperatorUsage.vue'
import PhaseMemory from '../ui/PhaseMemory.vue'
import { updateAlerts } from './memory'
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
const cache = computed(() => cacheDiagnosis(props.stats))
const diagnostic = computed(() => diagnosis(props.stats))
const alerts = computed(() => updateAlerts(props.stats))
const rate = computed(() => updateRate(props.stats))
const seconds = (n: number) => (n > 0 && n < 0.01 ? '<0.01' : n.toFixed(2)) + ' 秒'
</script>
<template>
  <details class="performance" v-if="stats.seconds > 0 && rows.length">
    <summary>
      训练阶段 {{ seconds(stats.seconds) }}
      <template v-if="rate">· 更新均速 {{ rate }}</template>
      <template v-if="stats.offloaded">· 卸载 {{ stats.offloaded }} 层</template>
      <template v-if="diagnostic">· {{ diagnostic.main }}占更新的 {{ diagnostic.percent }}%</template>
      <template v-if="alerts.length">· {{ alerts.length }} 项更新提醒</template>
    </summary>
    <p class="alert" v-for="alert in alerts" :key="alert">{{ alert }}</p>
    <p v-if="stats.update_checks">
      参数抽查 {{ stats.update_checks }} 次，{{ stats.update_changes }}
      次观察到变化。仅检查当前参与训练的少量参数。
    </p>
    <div class="phase" v-for="r in rows" :key="r.label">
      <span>{{ r.label }}</span>
      <div><i :style="{ width: r.fraction + '%' }"></i></div>
      <b>{{ seconds(r.seconds) }}</b>
    </div>
    <p>
      <template v-if="stats.updated != null">本次更新 {{ stats.updated }} 步。</template>
      均速仅按更新耗时计算。训练阶段含加载和初始化，排队与数据预处理发生在此之前。
    </p>
    <section v-if="diagnostic" class="diagnostic" aria-label="训练耗时诊断">
      <strong>
        单步耗时 · {{ stats.profile_cuda ? 'CUDA' : 'CPU' }} · {{ stats.profile_updates }} 步均值
      </strong>
      <div class="phase" v-for="r in diagnostic.rows" :key="r.key">
        <span>{{ r.label }}</span>
        <div><i :style="{ width: r.percent + '%' }"></i></div>
        <b>{{ r.ms.toFixed(2) }} ms</b>
      </div>
      <p>{{ diagnostic.tip }}</p>
      <p v-if="stats.profile_cuda">按主计算流计时，包含等待。异步传输与计算重叠的部分只计一次。</p>
    </section>
    <OperatorUsage :stats="stats" />
    <PhaseMemory :stats="stats" />
    <section v-if="cache" class="diagnostic cache-detail" aria-label="编码缓存读取">
      <strong>内存命中 {{ cache.percent }}% · {{ cache.hits }} / {{ cache.count }} 次</strong>
      <p>
        近期张量峰值 {{ bytes(stats.ram_cache_peak_bytes) }} / {{ bytes(stats.ram_cache_limit_bytes) }} ·
        读盘 {{ stats.cache_reads }} 次 · 淘汰 {{ stats.cache_evictions }} 次
      </p>
      <p v-if="stats.prefetched">
        预取 {{ stats.prefetched }} 份张量 · 提前就绪并使用 {{ stats.prefetch_hits }} 份 · 等待读完
        {{ stats.prefetch_joined }} 份
      </p>
      <p v-if="cache.hint">{{ cache.hint }}</p>
    </section>
    <p v-if="stats.activation_final_level != null">
      动态激活缓存 · 缩减 {{ stats.activation_reductions }} 次 · 恢复 {{ stats.activation_restores }} 次 ·
      结束时{{ ['关闭', '缩减', '保持初始设置'][stats.activation_final_level] }}
    </p>
    <p v-if="stats.peak_reserved_mib">
      训练进程显存保留峰值
      {{ (stats.peak_reserved_mib / 1024).toFixed(2) }} GiB，不含单独运行的图像和文本编码进程。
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
.diagnostic {
  padding: 16px;
  margin-top: 8px;
  background: var(--panel);
  border-radius: var(--radius-menu);
  font-variant-numeric: tabular-nums;
}
.diagnostic .phase:not(:first-of-type) i {
  opacity: 0.57;
}
.diagnostic strong {
  color: var(--fg);
}
.alert {
  color: var(--warn);
  background: var(--warn-bg);
  padding: 6px 10px;
}
.phase {
  display: grid;
  margin-top: 8px;
  grid-template-columns: 92px minmax(24px, 1fr) minmax(78px, auto);
  gap: 8px;
  align-items: center;
}
.phase div {
  border-radius: 4px;
  background: var(--raised);
}
.phase i {
  display: block;
  height: 6px;
  border-radius: inherit;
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
