<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import ProjectionStorageLine from './ProjectionStorageLine.vue'
import { computed } from 'vue'
import { ChevronDown } from '@lucide/vue'
import { display, megapixels } from '../flow/labels'
import { trainingDimensions } from '../flow/size'
import { loraName } from '../flow/adapterMode'
import { butterflySummary } from '../flow/trainingReport'
import type { Check } from '../flow/checkReport'

const props = defineProps<{ check: Check; workflowName?: string; stages?: string[] }>()

const config = computed(() => props.check.effective)
function schedule(steps: number, epochs: number, final: boolean, minutes = 0) {
  const intervals = [
    steps > 0 ? tx('每 {0} 步', steps) : '',
    epochs > 0 ? tx('每 {0} 轮', epochs) : '',
    minutes > 0 ? tx('距上次保存 {0} 分钟', minutes) : '',
  ].filter(Boolean)
  if (!intervals.length) return final ? tx('仅结束时') : tx('关闭自动保存')
  return intervals.join(tx('或')) + (final ? tx('及结束时') : tx('，结束时不保存'))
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
    variants: withEma ? tx('普通 + EMA') : tx('仅普通权重'),
    state:
      stateSteps < 0 && stateEpochs < 0 && last && !minutes
        ? tx('跟随权重')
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
    type === 'lora' ? loraName(c.lora?.dora, c.lora?.up_lr_ratio) : display(type),
    type === 'lora' && c.lora?.dora ? display(c.output?.dora_format ?? 'comfy') : '',
    type === 'boft' ? butterflySummary(props.check.estimates?.layer_map?.ranges) : '',
    min > 0
      ? tx('分层 Rank {0}', min === max ? min : min + '–' + max)
      : Number(rank) > 0 && !props.check.estimates?.groups?.length
        ? 'Rank ' + rank
        : type === 'lokr' && rank === 0
          ? tx('完整第二矩阵')
          : '',
    alpha != null && Number(rank) > 0 && !props.check.estimates?.groups?.length
      ? 'Alpha ' + (type === 'lokr' && alpha === 0 ? tx('{0}（自动）', rank) : alpha)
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
    c.runtime?.low_vram ? tx('极低显存模式') : '',
    c.runtime?.device === 'cuda' && !c.runtime.low_vram && Number(c.runtime.vram_budget_gib) > 0
      ? tx('预算 {0} GiB', c.runtime.vram_budget_gib)
      : '',
    c.runtime?.vae_encode_cpu ? tx('CPU 编码图像') : '',
    t?.precision ? tx('计算 {0}', display(t.precision)) : '',
    t?.adapter_precision
      ? tx('微调 {0}', t.adapter_precision === 'auto' ? tx('跟随模型') : display(t.adapter_precision))
      : '',
    c.runtime?.base_storage && !props.check.models?.projections
      ? tx('底模存储 {0}', display(c.runtime.base_storage))
      : '',
    c.output?.precision ? tx('导出 {0}', display(c.output.precision)) : '',
  ]
    .filter(Boolean)
    .join(' · ')
})
const pixelLimit = computed(() => {
  const data = config.value?.data
  if (props.stages?.length) {
    const preview = props.stages.join(' → ')
    return preview.length > 46
      ? tx('{0} 个数据集阶段', props.stages.length)
      : tx('数据集排布') + ' · ' + preview
  }
  if (Array.isArray(data?.resolutions)) return data.resolutions.join(' / ') + ' px'
  if (data?.megapixels !== undefined) return tx('像素上限 {0} MP', data.megapixels)
  if (data?.resolution)
    return tx('参考分辨率 {0}（上限约 {1}）', data.resolution, megapixels(Number(data.resolution)))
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
    steps ? tx('{0} 步', steps) : '',
    ratio > 0 ? Number((ratio * 100).toFixed(4)) + '%' : '',
  ].filter(Boolean)
  const stages = props.check.plan?.stages?.length || (Array.isArray(t.stages) ? t.stages.length : 0)
  return [
    display(t.optimizer),
    t.optimizer === 'muon' &&
    (t.muon_momentum_precision === 'int8' || t.muon_orthogonalization_precision === 'fp32')
      ? tx(
          '动量 {0} · 正交化 {1}',
          display(t.muon_momentum_precision ?? 'fp32'),
          display(t.muon_orthogonalization_precision ?? 'bf16'),
        )
      : '',
    ...(stages
      ? [tx('{0} 个训练阶段 · 学习率与预热按段设置', stages)]
      : [
          (t.optimizer === 'prodigy' ? tx('学习率倍率 ') : tx('学习率 ')) + t.learning_rate,
          display(t.schedule),
          t.schedule === 'dual_cosine' ? tx('首段末 8% · 重启 45% · 末步 1%') : '',
          t.schedule === 'cosine_restarts' ? tx('{0} 个周期', t.lr_cycles) : '',
          t.schedule === 'polynomial' ? tx('指数 {0}', t.lr_power) : '',
          warmup.length ? tx('预热 {0}', warmup.join(' / ')) : '',
          t.warmup_start_ratio
            ? tx('起始 {0}%', Number((Number(t.warmup_start_ratio) * 100).toFixed(4)))
            : '',
          t.hold_steps ? tx('峰值保持 {0} 步', t.hold_steps) : '',
          t.min_lr_ratio ? tx('最低 {0}%', Number((Number(t.min_lr_ratio) * 100).toFixed(4))) : '',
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
  return tx(
    '{0} · 梯度累积 {1}',
    (t.dynamic_batch_size ? tx('动态批次 ') : tx('批量 ')) + micro,
    t.gradient_accumulation_steps,
  )
})
</script>
<template>
  <div class="submit-summary summary-strip" v-if="config" :aria-label="tx('本次训练配置')">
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
      <span v-if="!stages?.length && config?.data?.buckets === false">{{ tx('方形裁切') }}</span>
      <span v-else-if="!stages?.length && config?.data?.bucket_step">
        {{ tx('分桶步长 {0} px', config.data.bucket_step) }}
      </span>
    </div>
    <div v-if="optimizer" class="facts-line">
      <span>{{ optimizer }}</span>
    </div>
    <div v-if="saving" class="facts-line save-summary">
      <span>{{ tx('权重输出 · {0} · {1}', saving.weights, saving.variants) }}</span>
      <span :title="tx('主动停止时仍会尽量保存最近完成的更新')">
        {{ tx('续训检查点 · {0}', saving.state) }}
        <template v-if="saving.keep">{{ tx('· 保留最近 {0} 个自动检查点', saving.keep) }}</template>
      </span>
    </div>
    <details v-if="check.preview" class="destination">
      <summary :title="check.preview">
        <ChevronDown class="disclosure-arrow" :size="15" aria-hidden="true" />
        <span>{{ tx('输出目录预览') }}</span>
        <b dir="rtl">{{ check.preview }}</b>
      </summary>
      <p>{{ check.preview }}</p>
      <small>{{ tx('创建任务时会分配实际序号，每次使用独立目录。') }}</small>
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
