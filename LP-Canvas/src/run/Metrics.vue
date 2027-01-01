<script setup lang="ts">
import { ref } from 'vue'
import { points } from './state'
import { speed, duration, type Run } from './protocol'
import SparkChart from './SparkChart.vue'
defineProps<{ run: Run }>()
const metric = ref<'loss' | 'lr' | 'it_per_sec'>('loss')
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
    <p v-if="run.error" class="error">{{ run.error }}</p>
    <div class="flex-row">
      <select v-model="metric" aria-label="曲线指标">
        <option value="loss">损失曲线</option>
        <option value="lr">学习率</option>
        <option value="it_per_sec">训练速度</option>
      </select>
      <small>{{ run.plan.steps_per_epoch }} 步 / 轮</small>
      <small v-if="points.length >= 1000">最近 1000 步</small>
      <small v-if="run.result?.metrics?.peak_allocated_mib">
        峰值显存 {{ (run.result.metrics.peak_allocated_mib / 1024).toFixed(2) }} GiB
      </small>
    </div>
    <SparkChart :points="points" :metric="metric" />
  </div>
</template>
<style scoped>
.progress-metrics {
  display: flex;
  flex-direction: column;
  gap: 10px;
  color: var(--muted);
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
