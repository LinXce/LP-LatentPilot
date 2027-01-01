<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { computed } from 'vue'
import { bytes } from '../format'
import { cacheDiagnosis, diagnosis } from './diagnosis'
import OperatorUsage from './OperatorUsage.vue'
import StepDiagnosis from './StepDiagnosis.vue'
import PhaseMemory from '../ui/PhaseMemory.vue'
import { updateAlerts } from './memory'
import { updateRate } from './protocol'
const props = defineProps<{ stats: Record<string, number>; expanded?: boolean }>()
const phases = computed(() => [
  ['setup_seconds', tx('加载与初始化')],
  ['update_seconds', tx('参数更新')],
  ['validation_seconds', tx('验证')],
  ['preview_seconds', tx('采样')],
  ['save_seconds', tx('保存')],
])
const rows = computed(() =>
  phases.value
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
const seconds = (n: number) => tx('{0} 秒', n > 0 && n < 0.01 ? '<0.01' : n.toFixed(2))
</script>
<template>
  <details class="performance" v-if="stats.seconds > 0 && rows.length" :open="expanded">
    <summary>
      {{ tx('训练阶段 {0}', seconds(stats.seconds)) }}
      <template v-if="rate">{{ tx('· 更新均速 {0}', rate) }}</template>
      <template v-if="stats.offloaded">{{ tx('· 卸载 {0} 层', stats.offloaded) }}</template>
      <template v-if="diagnostic">
        {{ tx('· {0}占更新的 {1}%', diagnostic.main, diagnostic.percent) }}
      </template>
      <template v-if="alerts.length">{{ tx('· {0} 项更新提醒', alerts.length) }}</template>
    </summary>
    <p class="alert" v-for="alert in alerts" :key="alert">{{ alert }}</p>
    <p v-if="stats.update_checks">
      {{
        tx(
          '参数抽查 {0} 次，{1} 次观察到变化。仅检查当前参与训练的少量参数。',
          stats.update_checks,
          stats.update_changes,
        )
      }}
    </p>
    <div class="phase" v-for="r in rows" :key="r.label">
      <span>{{ r.label }}</span>
      <div><i :style="{ width: r.fraction + '%' }"></i></div>
      <b>{{ seconds(r.seconds) }}</b>
    </div>
    <p>
      <template v-if="stats.updated != null">{{ tx('本次更新 {0} 步。', stats.updated) }}</template>
      {{ tx('均速仅按更新耗时计算。训练阶段含加载和初始化，排队与数据预处理发生在此之前。') }}
    </p>
    <StepDiagnosis v-if="diagnostic && !expanded" :stats="stats" />
    <OperatorUsage :stats="stats" />
    <PhaseMemory :stats="stats" />
    <section v-if="cache" class="diagnostic cache-detail" :aria-label="tx('编码缓存读取')">
      <strong>{{ tx('内存命中 {0}% · {1} / {2} 次', cache.percent, cache.hits, cache.count) }}</strong>
      <p>
        {{
          tx(
            '近期张量峰值 {0} / {1} · 读盘 {2} 次 · 淘汰 {3} 次',
            bytes(stats.ram_cache_peak_bytes),
            bytes(stats.ram_cache_limit_bytes),
            stats.cache_reads,
            stats.cache_evictions,
          )
        }}
      </p>
      <p v-if="stats.prefetched">
        {{
          tx(
            '预取 {0} 份张量 · 提前就绪并使用 {1} 份 · 等待读完 {2} 份',
            stats.prefetched,
            stats.prefetch_hits,
            stats.prefetch_joined,
          )
        }}
      </p>
      <p v-if="cache.hint">{{ cache.hint }}</p>
    </section>
    <p v-if="stats.checkpoint_total_blocks">
      {{
        tx(
          '结束时梯度检查点覆盖 {0} / {1} 块，其中 {2} 块允许保留注意力结果。',
          stats.checkpoint_blocks,
          stats.checkpoint_total_blocks,
          stats.checkpoint_attention_blocks,
        )
      }}
    </p>
    <p v-if="stats.activation_final_level != null">
      {{
        tx(
          '动态激活缓存 · 缩减 {0} 次 · 恢复 {1} 次 · 结束时{2}',
          stats.activation_reductions,
          stats.activation_restores,
          [tx('关闭'), tx('为缩减档'), tx('为初始档')][stats.activation_final_level],
        )
      }}
    </p>
    <p
      v-if="
        stats.adaptive_matched_pairs &&
        stats.adaptive_initial_images_per_sec > 0 &&
        stats.adaptive_reduced_images_per_sec > 0
      "
    >
      {{
        tx(
          '同类批次 {0} 对 · 初始 {1} 张/秒 · 缩减 {2} 张/秒。保留门槛为初始吞吐的 {3}%， {4}。',
          stats.adaptive_matched_pairs,
          stats.adaptive_initial_images_per_sec.toFixed(4),
          stats.adaptive_reduced_images_per_sec.toFixed(4),
          stats.adaptive_min_throughput_pct,
          stats.adaptive_prefer_reduced ? tx('优先缩减档') : tx('显存允许时恢复初始档'),
        )
      }}
    </p>
    <p v-if="stats.adaptive_checks">
      {{
        tx(
          '共检查 {0} 次，余量紧张 {1} 次，其中提前预判 {2} 次。检查时最低可用 {3} MiB。',
          stats.adaptive_checks,
          stats.adaptive_pressure_checks,
          stats.adaptive_predicted_checks,
          stats.adaptive_min_free_mib,
        )
      }}
      <template v-if="stats.adaptive_budget_mib">
        {{ tx('预算 {0} MiB。', stats.adaptive_budget_mib) }}
      </template>
      <template v-if="stats.residency_moves">
        {{
          tx(
            '冻结投影搬运 {0} 次，最多临时卸载 {1} 层。',
            stats.residency_moves,
            stats.residency_peak_host_blocks,
          )
        }}
      </template>
    </p>
    <p v-if="stats.peak_reserved_mib">
      {{
        tx(
          '训练进程显存保留峰值 {0} GiB，不含单独运行的图像和文本编码进程。',
          (stats.peak_reserved_mib / 1024).toFixed(2),
        )
      }}
    </p>
    <p v-if="stats.peak_process_mib">
      {{
        tx(
          '训练进程内存峰值 {0} GiB，包含驻留在系统内存中的文件映射和缓存。',
          (stats.peak_process_mib / 1024).toFixed(2),
        )
      }}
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
