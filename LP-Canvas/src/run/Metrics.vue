<script setup lang="ts">
import { ref, computed } from 'vue'
import { metricLabels, type Metric } from './curves'
import GradientDetails from './GradientDetails.vue'
import { points, traces } from './state'
import RunAdvice from './RunAdvice.vue'
import { currentStep, speed, duration, updateRate, finished, type Run } from './protocol'
import Performance from './Performance.vue'
import SparkChart from './SparkChart.vue'
const props = defineProps<{ run: Run }>()
const metrics = computed(() => metricLabels(props.run.progress?.slider_mode))
const ended = computed(() => finished(props.run.status))
const paused = computed(() => props.run.status === 'running' && props.run.live?.paused)
const measured = computed(() =>
  props.run.progress?.step === currentStep(props.run) ? props.run.progress : null,
)
const average = computed(() =>
  ended.value && props.run.result?.metrics ? updateRate(props.run.result.metrics) : undefined,
)
const metric = ref<Metric>('loss')
const validation = computed(() => traces.value.validation.at(-1))
</script>
<template>
  <div class="progress-metrics scroll">
    <RunAdvice :run="run" />
    <div v-if="measured?.stage_index" class="flex-row stage-progress">
      <strong>第 {{ measured.stage_index }} / {{ measured.stage_count }} 段</strong>
      <span>{{ measured.stage_step }} / {{ measured.stage_steps }} 步</span>
      <small>
        {{ measured.stage_trainable?.toLocaleString() }} 个可训练参数 · 继承
        {{ measured.stage_inherited }} 份状态
      </small>
    </div>
    <template v-if="run.status !== 'canceled' && (!ended || run.progress || run.result?.metrics?.updated)">
      <div class="facts">
        <span>
          训练轮次
          <b>{{ measured?.epoch ?? '—' }} / {{ run.plan.total_epochs || '—' }}</b>
        </span>
        <span>
          更新步数
          <b>{{ currentStep(run) || '—' }} / {{ run.plan.total_steps || '—' }}</b>
        </span>
        <span>
          {{ average ? '更新均速' : ended ? '末次速度' : '训练速度' }}
          <b>{{ paused ? '已暂停' : average || speed(measured?.it_per_sec) }}</b>
        </span>
        <span>
          {{ ended ? '本次训练用时' : '剩余更新用时' }}
          <b>
            {{
              duration(
                ended
                  ? run.result?.metrics?.seconds
                  : run.status === 'running' && !paused
                    ? measured?.eta_seconds
                    : undefined,
              )
            }}
          </b>
        </span>
        <span>
          损失
          <b>{{ measured?.loss?.toPrecision(5) ?? '—' }}</b>
        </span>
        <span>
          学习率
          <b>{{ measured?.lr?.toPrecision(4) ?? '—' }}</b>
        </span>
      </div>
      <div class="evaluation" v-if="validation?.validation_loss != null">
        <span>
          验证损失
          <b>{{ validation.validation_loss?.toPrecision(6) }}</b>
          · 第 {{ validation.step }} 步
          <template v-if="validation.validation_examples != null">
            · {{ validation.validation_examples }}
            {{ run.progress?.slider_mode === 'paired' ? '对' : '张' }}
          </template>
        </span>
        <span v-if="validation.best_validation_loss != null">
          本次最低
          <b>{{ validation.best_validation_loss?.toPrecision(6) }}</b>
          <template v-if="validation.best_validation_step != null">
            · 第 {{ validation.best_validation_step }} 步
          </template>
        </span>
        <span v-if="validation.validation_seconds != null">
          累计验证 {{ validation.validation_seconds.toFixed(2) }} 秒
        </span>
      </div>
      <div class="flex-row">
        <select v-model="metric" aria-label="曲线指标">
          <option v-for="(label, key) in metrics" :key="key" :value="key">{{ label }}</option>
        </select>
        <small v-if="run.plan.pending">模型补齐后计算批次和步数</small>
        <small v-else-if="run.plan.steps_per_epoch != null">{{ run.plan.steps_per_epoch }} 步 / 轮</small>
        <small v-if="run.result?.metrics?.peak_allocated_mib">
          峰值显存 {{ (run.result.metrics.peak_allocated_mib / 1024).toFixed(2) }} GiB
        </small>
      </div>
      <SparkChart
        :key="run.id"
        :run="run.id"
        :points="points"
        :metric="metric"
        :metric-label="metrics[metric]"
      />
      <Performance v-if="run.result?.metrics" :stats="run.result.metrics" :key="run.id" />
      <GradientDetails :traces="traces" :run="run.id" :key="'grad-' + run.id" />
    </template>
  </div>
</template>
<style scoped>
.progress-metrics {
  display: flex;
  flex-direction: column;
  gap: 8px;
  color: var(--muted);
}
.evaluation,
.progress-metrics .flex-row {
  flex-wrap: wrap;
}
.evaluation {
  display: flex;
  gap: 4px 16px;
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
  gap: 16px;
  padding: 4px 0;
  font-variant-numeric: tabular-nums lining-nums;
}
.facts b {
  display: block;
  margin-top: 4px;
  font-size: 16px;
  line-height: 1.3;
  overflow-wrap: anywhere;
  color: var(--fg);
  font-weight: 550;
}
.facts span:nth-child(2) b {
  color: var(--a);
}
.progress-metrics select {
  padding: 4px 8px;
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
