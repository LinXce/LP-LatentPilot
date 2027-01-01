<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { display } from '../flow/labels'
import type { Plan } from '../flow/checkReport'
defineProps<{ stages: NonNullable<Plan['stages']>; multiplier: boolean }>()
</script>
<template>
  <section class="stage-plan">
    <strong>{{ tx('训练阶段 · {0} 段', stages.length) }}</strong>
    <p>{{ tx('各段在微调算法选定的层内生效，始终保留之前的权重。学习率曲线按段重新计算。') }}</p>
    <div v-for="s in stages" :key="s.index" class="phase">
      <b>{{ tx('第 {0} 段', s.index) }}</b>
      <span>{{ tx('第 {0}–{1} 步', s.start, s.end) }}</span>
      <span>
        {{
          tx(
            '{0} {1} · {2} · 预热 {3} 步',
            multiplier ? tx('学习率倍率') : tx('学习率'),
            s.learning_rate,
            display(s.schedule),
            s.warmup_steps,
          )
        }}
      </span>
      <span>{{ s.index === 1 ? tx('初始化') : display(s.stage_optimizer) }}</span>
      <small>
        {{ s.blocks.length ? tx('层号 {0}', s.blocks.join(tx('、'))) : tx('所选层') }} ·
        {{ s.projections.length ? s.projections.join(tx('、')) : display(s.targets) }}
      </small>
    </div>
  </section>
</template>
<style scoped>
.stage-plan {
  margin-block: 16px;
}
.phase {
  display: grid;
  grid-template-columns: auto minmax(7em, auto) minmax(12em, 1fr) 8em;
  gap: 6px 12px;
  align-items: center;
  font-size: 13px;
  padding: 9px 12px;
  background: var(--panel);
  border-bottom: 1px solid var(--line);
}
.phase b {
  color: var(--a);
}
.phase small {
  grid-column: 2/-1;
  color: var(--muted);
  overflow-wrap: anywhere;
}
@media (max-width: 780px) {
  .phase {
    grid-template-columns: auto 1fr;
  }
  .phase small {
    grid-column: 1/-1;
  }
}
</style>
