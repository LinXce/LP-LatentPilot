<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import TrainingTimeline from '../ui/TrainingTimeline.vue'
import { snapshot } from '../client'
import { computed } from 'vue'
import GradientDetails from './GradientDetails.vue'
import { traces } from './state'
import RunAdvice from './RunAdvice.vue'
import { currentStep, finished, type Run } from './protocol'
import RunFacts from './RunFacts.vue'
import Performance from './Performance.vue'
import TrainingCurve from './TrainingCurve.vue'
const props = defineProps<{ run: Run }>()
const ended = computed(() => finished(props.run.status))
const measured = computed(() =>
  props.run.progress?.step === currentStep(props.run) ? props.run.progress : null,
)
const validation = computed(() => traces.value.validation.at(-1))
</script>
<template>
  <div class="progress-metrics scroll">
    <RunAdvice :run="run" />
    <div v-if="measured?.stage_index" class="flex-row stage-progress">
      <strong>{{ tx('第 {0} / {1} 段', measured.stage_index, measured.stage_count) }}</strong>
      <span>{{ tx('{0} / {1} 步', measured.stage_step, measured.stage_steps) }}</span>
      <small>
        {{
          tx(
            '{0} 个可训练参数 · 继承 {1} 份状态',
            measured.stage_trainable?.toLocaleString(),
            measured.stage_inherited,
          )
        }}
      </small>
    </div>
    <template v-if="run.status !== 'canceled' && (!ended || run.progress || run.result?.metrics?.updated)">
      <RunFacts :run="run" />
      <TrainingTimeline
        v-if="
          !run.plan.pending &&
          run.plan.steps_per_epoch &&
          snapshot.capabilities.features.includes('training_timeline')
        "
        :key="run.id"
        :run="run"
      />
      <div class="evaluation" v-if="validation?.validation_loss != null">
        <span>
          {{ tx('验证损失') }}
          <b>{{ validation.validation_loss?.toPrecision(6) }}</b>
          {{ tx('· 第 {0} 步', validation.step) }}
          <template v-if="validation.validation_examples != null">
            · {{ validation.validation_examples }}
            {{ run.progress?.slider_mode === 'paired' ? tx('对') : tx('张') }}
          </template>
        </span>
        <span v-if="validation.best_validation_loss != null">
          {{ tx('本次最低') }}
          <b>{{ validation.best_validation_loss?.toPrecision(6) }}</b>
          <template v-if="validation.best_validation_step != null">
            {{ tx('· 第 {0} 步', validation.best_validation_step) }}
          </template>
        </span>
        <span v-if="validation.validation_seconds != null">
          {{ tx('累计验证 {0} 秒', validation.validation_seconds.toFixed(2)) }}
        </span>
      </div>
      <TrainingCurve :key="run.id" :run="run" />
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
.progress-metrics small {
  font-size: 12px;
}
</style>
