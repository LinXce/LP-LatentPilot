<script setup lang="ts">
import { ref, computed } from 'vue'
import { metrics, type Metric } from './curves'
import GradientDetails from './GradientDetails.vue'
import { points, traces } from './state'
import { speed, duration, type Run } from './protocol'
import Performance from './Performance.vue'
import SparkChart from './SparkChart.vue'
defineProps<{ run: Run }>()
const metric = ref<Metric>('loss')
const validation = computed(() => traces.value.validation.at(-1))
const chart = computed(() => (metric.value === 'validation_loss' ? traces.value.validation : points.value))
</script>
<template>
  <div class="progress-metrics scroll">
    <div class="facts">
      <span>
        训练轮次
        <b>{{ run.progress?.epoch ?? '—' }} / {{ run.plan.total_epochs }}</b>
      </span>
      <span>
        更新步数
        <b>{{ run.progress?.step ?? (run.start_step || '—') }} / {{ run.plan.total_steps }}</b>
      </span>
      <span>
        训练速度
        <b>{{ speed(run.progress?.it_per_sec) }}</b>
      </span>
      <span>
        剩余更新用时
        <b>{{ duration(run.progress?.eta_seconds) }}</b>
      </span>
      <span>
        损失
        <b>{{ run.progress?.loss?.toPrecision(5) ?? '—' }}</b>
      </span>
      <span>
        学习率
        <b>{{ run.progress?.lr?.toPrecision(4) ?? '—' }}</b>
      </span>
    </div>
    <div class="evaluation" v-if="validation">
      <span>
        验证损失
        <b>{{ validation.validation_loss?.toPrecision(6) }}</b>
        · 第 {{ validation.step }} 步 · {{ validation.validation_examples }} 张
      </span>
      <span>
        本次最低
        <b>{{ validation.best_validation_loss?.toPrecision(6) }}</b>
        · 第 {{ validation.best_validation_step }} 步
      </span>
      <span>累计验证 {{ validation.validation_seconds?.toFixed(2) }} 秒</span>
    </div>
    <p v-if="run.error" class="error">{{ run.error }}</p>
    <div class="flex-row">
      <select v-model="metric" aria-label="曲线指标">
        <option v-for="(label, key) in metrics" :key="key" :value="key">{{ label }}</option>
      </select>
      <small>{{ run.plan.steps_per_epoch }} 步 / 轮</small>
      <small v-if="chart.length >= 1000">最近 1000 个记录点</small>
      <small v-if="run.result?.metrics?.peak_allocated_mib">
        峰值显存 {{ (run.result.metrics.peak_allocated_mib / 1024).toFixed(2) }} GiB
      </small>
    </div>
    <SparkChart :points="chart" :metric="metric" />
    <Performance v-if="run.result?.metrics" :stats="run.result.metrics" :key="run.id" />
    <GradientDetails :traces="traces" :run="run.id" :key="'grad-' + run.id" />
  </div>
</template>
<style scoped>
.progress-metrics {
  display: flex;
  flex-direction: column;
  gap: 10px;
  color: var(--muted);
}
.evaluation,
.progress-metrics .flex-row {
  flex-wrap: wrap;
}
.evaluation {
  display: flex;
  gap: 2px 18px;
  font-size: 12px;
}
.evaluation b {
  color: var(--fg);
  font-weight: 550;
}
.facts {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  font-size: 12px;
  gap: 14px;
  padding: 5px 0 3px;
}
.facts b {
  display: block;
  margin-top: 3px;
  font-size: 15px;
  color: var(--fg);
  font-weight: 550;
}
.facts span:nth-child(2) b {
  color: var(--a);
}
.progress-metrics p {
  font-size: 13px;
  margin: 3px;
  overflow-wrap: anywhere;
}
.progress-metrics select {
  padding: 4px 6px;
  font-size: 12px;
}
.progress-metrics small {
  font-size: 12px;
}
@media (max-width: 990px) {
  .facts {
    grid-template-columns: repeat(3, 1fr);
  }
  .facts b {
    font-size: 13px;
  }
}
@media (max-width: 560px) {
  .facts {
    grid-template-columns: repeat(2, 1fr);
    gap: 5px;
  }
  .progress-metrics select {
    max-width: 120px;
  }
}
</style>
