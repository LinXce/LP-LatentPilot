<script setup lang="ts">
import { computed } from 'vue'
import { display, megapixels } from '../flow/labels'
import { check, checkedFlow } from '../flow/preflight'

const config = computed(() => check.value?.effective)
function schedule(steps: number, epochs: number, final: boolean) {
  const intervals = [
    steps > 0 ? '每 ' + steps + ' 步' : '',
    epochs > 0 ? '每 ' + epochs + ' 轮' : '',
  ].filter(Boolean)
  if (!intervals.length) return final ? '仅结束时' : '关闭自动保存'
  return intervals.join('或') + (final ? '及结束时' : '，结束时不保存')
}
const saving = computed(() => {
  const t = config.value?.training
  if (t?.save_every == null) return
  const steps = Number(t.save_every),
    epochs = Number(t.save_every_epochs ?? 0)
  const stateSteps = Number(t.checkpoint_every ?? -1),
    stateEpochs = Number(t.checkpoint_every_epochs ?? -1)
  const last = t.checkpoint_at_end !== false
  const withEma = Number(t.ema_window) > 0 && config.value?.output?.export_ema !== false
  return {
    weights: schedule(steps, epochs, true),
    variants: withEma ? '普通 + EMA' : '仅普通权重',
    state:
      stateSteps < 0 && stateEpochs < 0 && last
        ? '跟随权重'
        : schedule(stateSteps < 0 ? steps : stateSteps, stateEpochs < 0 ? epochs : stateEpochs, last),
  }
})
const model = computed(() => {
  const c = config.value
  if (!c) return ''
  const type = String(c.components?.adapter ?? '')
  const rank = c[type]?.rank
  const alpha = c[type]?.alpha
  return [
    display(c.components?.base_model),
    display(type),
    Number(rank) > 0 && !check.value?.estimates?.groups?.length
      ? 'Rank ' + rank
      : type === 'lokr' && rank === 0
        ? '完整第二矩阵'
        : '',
    alpha != null && Number(rank) > 0 && !check.value?.estimates?.groups?.length
      ? 'Alpha ' + (type === 'lokr' && alpha === 0 ? rank + '（自动）' : alpha)
      : '',
  ]
    .filter(Boolean)
    .join(' · ')
})
const compute = computed(() => {
  const c = config.value
  if (!c) return ''
  const t = c.training
  return [
    display(c.runtime?.device),
    c.runtime?.low_vram ? '显存优先' : '',
    c.runtime?.device === 'cuda' && !c.runtime.low_vram && Number(c.runtime.vram_budget_gib) > 0
      ? `预算 ${c.runtime.vram_budget_gib} GiB`
      : '',
    c.runtime?.vae_encode_cpu ? 'CPU 编码图像' : '',
    t?.precision ? '模型 ' + display(t.precision) : '',
    t?.adapter_precision
      ? '微调 ' + (t.adapter_precision === 'auto' ? '跟随模型' : display(t.adapter_precision))
      : '',
    c.runtime?.base_storage ? '底模存储 ' + display(c.runtime.base_storage) : '',
    c.output?.precision ? '导出 ' + display(c.output.precision) : '',
    c.data?.megapixels !== undefined
      ? `像素上限 ${c.data.megapixels} MP`
      : c.data?.resolution
        ? `分辨率 ${c.data.resolution}（上限约 ${megapixels(Number(c.data.resolution))}）`
        : '',
  ]
    .filter(Boolean)
    .join(' · ')
})
const optimizer = computed(() => {
  const t = config.value?.training
  if (!t?.optimizer) return ''
  const steps = check.value?.plan?.warmup_steps ?? t.warmup_steps
  const ratio = Number(t.warmup_ratio)
  const warmup = [
    steps ? steps + ' 步' : '',
    ratio > 0 ? Number((ratio * 100).toFixed(4)) + '%' : '',
  ].filter(Boolean)
  return [
    display(t.optimizer),
    '学习率 ' + t.learning_rate,
    display(t.schedule),
    t.schedule === 'cosine_restarts' ? t.lr_cycles + ' 个周期' : '',
    t.schedule === 'polynomial' ? '指数 ' + t.lr_power : '',
    warmup.length ? '预热 ' + warmup.join(' / ') : '',
    t.warmup_start_ratio ? '起始 ' + Number((Number(t.warmup_start_ratio) * 100).toFixed(4)) + '%' : '',
    t.hold_steps ? '峰值保持 ' + t.hold_steps + ' 步' : '',
    t.min_lr_ratio ? '最低 ' + Number((Number(t.min_lr_ratio) * 100).toFixed(4)) + '%' : '',
  ]
    .filter(Boolean)
    .join(' · ')
})
const batch = computed(() => {
  const t = config.value?.training
  if (!t?.batch_size || !t.gradient_accumulation_steps) return ''
  const plan = check.value?.plan
  const micro =
    plan?.batch_min && plan?.batch_max && plan.batch_min !== plan.batch_max
      ? plan.batch_min + '–' + plan.batch_max
      : t.batch_size
  return (
    (t.dynamic_batch_size ? '动态批次 ' : '批量 ') + micro + ' · 梯度累积 ' + t.gradient_accumulation_steps
  )
})
</script>
<template>
  <div class="submit-summary" v-if="config" aria-label="本次训练配置">
    <div class="plan-heading">
      <strong>{{ config.output?.name || checkedFlow?.name }}</strong>
      <span>{{ model }}</span>
    </div>
    <div class="facts-line">
      <span>{{ compute }}</span>
      <span>{{ batch }}</span>
    </div>
    <div v-if="optimizer" class="facts-line">
      <span>{{ optimizer }}</span>
    </div>
    <div v-if="saving" class="facts-line save-summary">
      <span>权重输出 · {{ saving.weights }} · {{ saving.variants }}</span>
      <span title="主动停止时仍会尽量保存最近完成的更新">续训检查点 · {{ saving.state }}</span>
    </div>
    <details v-if="check?.preview" class="destination">
      <summary :title="check.preview">
        <span>输出目录预览</span>
        <b dir="rtl">{{ check.preview }}</b>
      </summary>
      <p>{{ check.preview }}</p>
      <small>创建任务时会分配实际序号，每次使用独立目录。</small>
    </details>
  </div>
</template>
<style scoped>
.submit-summary {
  display: grid;
  gap: 7px;
  padding: 12px 14px;
  margin-bottom: 13px;
  background: var(--raised);
  border-left: 3px solid var(--a);
  font-size: 13px;
  overflow-wrap: anywhere;
  min-width: 0;
}
.plan-heading,
.facts-line {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 5px 18px;
  flex-wrap: wrap;
}
.plan-heading strong {
  font: 600 15px/1.45 var(--sans);
}
.plan-heading span {
  color: var(--a);
}
.facts-line,
small {
  color: var(--muted);
}
.destination {
  margin: 0;
  min-width: 0;
}
.destination summary {
  display: flex;
  gap: 7px;
  align-items: center;
  min-width: 0;
  cursor: pointer;
}
.destination summary::before {
  content: '▸';
  color: var(--a);
}
.destination[open] summary::before {
  content: '▾';
}
.destination summary span {
  white-space: nowrap;
}
.destination b {
  font-weight: 400;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  color: var(--muted);
}
.destination[open] b {
  display: none;
}
.destination p {
  margin: 4px 0;
  user-select: all;
}
</style>
