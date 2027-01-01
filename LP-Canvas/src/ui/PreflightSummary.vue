<script setup lang="ts">
import ProjectionStorageLine from './ProjectionStorageLine.vue'
import { computed } from 'vue'
import { ChevronDown } from '@lucide/vue'
import { display, megapixels } from '../flow/labels'
import { trainingDimensions } from '../flow/size'
import type { Check } from '../flow/checkReport'

const props = defineProps<{ check: Check; workflowName?: string }>()

const config = computed(() => props.check.effective)
function schedule(steps: number, epochs: number, final: boolean, minutes = 0) {
  const intervals = [
    steps > 0 ? '每 ' + steps + ' 步' : '',
    epochs > 0 ? '每 ' + epochs + ' 轮' : '',
    minutes > 0 ? '距上次保存 ' + minutes + ' 分钟' : '',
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
  const minutes = Number(t.checkpoint_minutes ?? 0)
  const withEma = Number(t.ema_window) > 0 && config.value?.output?.export_ema !== false
  return {
    weights: schedule(steps, epochs, true),
    variants: withEma ? '普通 + EMA' : '仅普通权重',
    state:
      stateSteps < 0 && stateEpochs < 0 && last && !minutes
        ? '跟随权重'
        : schedule(
            stateSteps < 0 ? steps : stateSteps,
            stateEpochs < 0 ? epochs : stateEpochs,
            last,
            minutes,
          ),
    keep: Number(t.checkpoint_keep ?? 0),
  }
})
const model = computed(() => {
  const c = config.value
  if (!c) return ''
  const type = String(c.components?.adapter ?? '')
  const rank = c[type]?.rank
  const alpha = c[type]?.alpha
  const layerRanks =
    type === 'lora' && Array.isArray(c.lora?.block_ranks) && c.lora.block_ranks.some(Boolean)
      ? props.check.estimates?.layer_map?.ranges.filter((g) => g.index > 0).map((g) => g.rank)
      : undefined
  const min = layerRanks?.length ? Math.min(...layerRanks) : 0
  const max = layerRanks?.length ? Math.max(...layerRanks) : 0
  return [
    display(c.components?.base_model),
    type === 'lora' && c.lora?.dora ? 'DoRA · ' + display(c.output?.dora_format ?? 'comfy') : display(type),
    min > 0
      ? '分层 Rank ' + (min === max ? min : min + '–' + max)
      : Number(rank) > 0 && !props.check.estimates?.groups?.length
        ? 'Rank ' + rank
        : type === 'lokr' && rank === 0
          ? '完整第二矩阵'
          : '',
    alpha != null && Number(rank) > 0 && !props.check.estimates?.groups?.length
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
    c.runtime?.low_vram ? '极低显存模式' : '',
    c.runtime?.device === 'cuda' && !c.runtime.low_vram && Number(c.runtime.vram_budget_gib) > 0
      ? `预算 ${c.runtime.vram_budget_gib} GiB`
      : '',
    c.runtime?.vae_encode_cpu ? 'CPU 编码图像' : '',
    t?.precision ? '计算 ' + display(t.precision) : '',
    t?.adapter_precision
      ? '微调 ' + (t.adapter_precision === 'auto' ? '跟随模型' : display(t.adapter_precision))
      : '',
    c.runtime?.base_storage && !props.check.models?.projections
      ? '底模存储 ' + display(c.runtime.base_storage)
      : '',
    c.output?.precision ? '导出 ' + display(c.output.precision) : '',
  ]
    .filter(Boolean)
    .join(' · ')
})
const pixelLimit = computed(() => {
  const data = config.value?.data
  if (data?.megapixels !== undefined) return `像素上限 ${data.megapixels} MP`
  if (data?.resolution)
    return `参考分辨率 ${data.resolution}（上限约 ${megapixels(Number(data.resolution))}）`
})
const dimensions = computed(() =>
  trainingDimensions(props.check.plan?.by_resolution, config.value?.data?.slider_mode === 'text'),
)
const optimizer = computed(() => {
  const t = config.value?.training
  if (!t?.optimizer) return ''
  const steps = props.check.plan?.warmup_steps ?? t.warmup_steps
  const ratio = Number(t.warmup_ratio)
  const warmup = [
    steps ? steps + ' 步' : '',
    ratio > 0 ? Number((ratio * 100).toFixed(4)) + '%' : '',
  ].filter(Boolean)
  const stages = props.check.plan?.stages?.length || (Array.isArray(t.stages) ? t.stages.length : 0)
  return [
    display(t.optimizer),
    t.optimizer === 'muon' &&
    (t.muon_momentum_precision === 'int8' || t.muon_orthogonalization_precision === 'fp32')
      ? '动量 ' +
        display(t.muon_momentum_precision ?? 'fp32') +
        ' · 正交化 ' +
        display(t.muon_orthogonalization_precision ?? 'bf16')
      : '',
    ...(stages
      ? [stages + ' 个训练阶段 · 学习率与预热按段设置']
      : [
          (t.optimizer === 'prodigy' ? '学习率倍率 ' : '学习率 ') + t.learning_rate,
          display(t.schedule),
          t.schedule === 'cosine_restarts' ? t.lr_cycles + ' 个周期' : '',
          t.schedule === 'polynomial' ? '指数 ' + t.lr_power : '',
          warmup.length ? '预热 ' + warmup.join(' / ') : '',
          t.warmup_start_ratio
            ? '起始 ' + Number((Number(t.warmup_start_ratio) * 100).toFixed(4)) + '%'
            : '',
          t.hold_steps ? '峰值保持 ' + t.hold_steps + ' 步' : '',
          t.min_lr_ratio ? '最低 ' + Number((Number(t.min_lr_ratio) * 100).toFixed(4)) + '%' : '',
        ]),
  ]
    .filter(Boolean)
    .join(' · ')
})
const batch = computed(() => {
  const t = config.value?.training
  if (!t?.batch_size || !t.gradient_accumulation_steps) return ''
  const plan = props.check.plan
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
  <div class="submit-summary summary-strip" v-if="config" aria-label="本次训练配置">
    <div class="plan-heading">
      <strong>{{ config.output?.name || workflowName }}</strong>
      <span>{{ model }}</span>
    </div>
    <div class="facts-line">
      <span>{{ compute }}</span>
      <span>{{ batch }}</span>
    </div>
    <ProjectionStorageLine
      v-if="check.models?.projections"
      :profile="check.models.projections"
      :runtime="config?.runtime"
    />
    <div v-if="dimensions || pixelLimit" class="facts-line">
      <strong v-if="dimensions" class="training-size">{{ dimensions }}</strong>
      <span v-if="pixelLimit">{{ pixelLimit }}</span>
    </div>
    <div v-if="optimizer" class="facts-line">
      <span>{{ optimizer }}</span>
    </div>
    <div v-if="saving" class="facts-line save-summary">
      <span>权重输出 · {{ saving.weights }} · {{ saving.variants }}</span>
      <span title="主动停止时仍会尽量保存最近完成的更新">
        续训检查点 · {{ saving.state }}
        <template v-if="saving.keep">· 保留最近 {{ saving.keep }} 个自动检查点</template>
      </span>
    </div>
    <details v-if="check.preview" class="destination">
      <summary :title="check.preview">
        <ChevronDown class="disclosure-arrow" :size="15" aria-hidden="true" />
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
  gap: 8px;
  padding: 12px 16px;
  margin-bottom: 16px;
  font-size: 13px;
  overflow-wrap: anywhere;
  min-width: 0;
}
.plan-heading,
.facts-line {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 4px 16px;
  flex-wrap: wrap;
}
.plan-heading strong {
  font: 600 15px/1.45 var(--sans);
}
.plan-heading span,
.training-size {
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
  gap: 8px;
  align-items: center;
  min-width: 0;
  cursor: pointer;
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
