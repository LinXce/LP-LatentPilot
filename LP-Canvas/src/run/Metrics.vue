<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import TrainingTimeline from '../ui/TrainingTimeline.vue'
import { snapshot } from '../client'
import { computed } from 'vue'
import GradientDetails from './GradientDetails.vue'
import { traces } from './state'
import RunAdvice from './RunAdvice.vue'
import { currentStep, speed, duration, updateRate, finished, type Run } from './protocol'
import Performance from './Performance.vue'
import TrainingCurve from './TrainingCurve.vue'
const props = defineProps<{ run: Run }>()
const ended = computed(() => finished(props.run.status))
const paused = computed(() => props.run.status === 'running' && props.run.live?.paused)
const measured = computed(() =>
  props.run.progress?.step === currentStep(props.run) ? props.run.progress : null,
)
const average = computed(() =>
  ended.value && props.run.result?.metrics ? updateRate(props.run.result.metrics) : undefined,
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
      <div class="facts">
        <span>
          {{ tx('训练轮次') }}
          <b>{{ measured?.epoch ?? '—' }} / {{ run.plan.total_epochs || '—' }}</b>
        </span>
        <span>
          {{ tx('更新步数') }}
          <b>{{ currentStep(run) || '—' }} / {{ run.plan.total_steps || '—' }}</b>
        </span>
        <span>
          {{ average ? tx('更新均速') : ended ? tx('末次速度') : tx('训练速度') }}
          <b>{{ paused ? tx('已暂停') : average || speed(measured?.it_per_sec) }}</b>
        </span>
        <span>
          {{ ended ? tx('本次训练用时') : tx('剩余更新用时') }}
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
          {{ tx('损失') }}
          <b>{{ measured?.loss?.toPrecision(5) ?? '—' }}</b>
        </span>
        <span>
          {{ tx('学习率') }}
          <b>{{ measured?.lr?.toPrecision(4) ?? '—' }}</b>
        </span>
      </div>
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
