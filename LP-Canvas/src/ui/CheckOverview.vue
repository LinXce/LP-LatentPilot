<script setup lang="ts">
import TrainingTimeline from './TrainingTimeline.vue'
import { computed } from 'vue'
import { AlertTriangle } from '@lucide/vue'
import { placementEstimate, type Check } from '../flow/checkReport'
import type { Workflow } from '../flow/types'
import { display, label, megapixels } from '../flow/labels'
import { bytes } from '../format'
import PreflightSummary from './PreflightSummary.vue'
import ProjectionStorageLine from './ProjectionStorageLine.vue'
import AccelerationDetails from './AccelerationDetails.vue'
import OperatorCandidates from './OperatorCandidates.vue'
import RunForecast from './RunForecast.vue'
import PreviousSettings from './PreviousSettings.vue'
import BatchReport from './BatchReport.vue'
import StagePlan from './StagePlan.vue'
import SliderSummary from './SliderSummary.vue'
import TrainingLayers from './TrainingLayers.vue'
import MemorySchedule from './MemorySchedule.vue'

const props = defineProps<{ info: Check; flow?: Workflow }>()
const emit = defineEmits<{ locate: [node: string, field: string] }>()
const showsPlan = computed(() => ['train', 'plan_preview'].includes(props.info.scope))
const showsBatches = computed(() => showsPlan.value || props.info.scope === 'statistics')
const devicePlan = computed(() => placementEstimate(props.info.estimates))
const budgetWarning = computed(() => {
  const estimate = props.info.estimates
  if (
    !estimate?.budget_device_bytes ||
    !devicePlan.value.need ||
    devicePlan.value.need <= estimate.budget_device_bytes
  )
    return
  const owner = props.info.sources?.['runtime.vram_budget_gib']
  return {
    need: bytes(devicePlan.value.need),
    budget: bytes(estimate.budget_device_bytes),
    source: props.flow?.nodes.find((n) => n.id === owner)?.id,
  }
})

const origin: Record<string, string> = {
  explicit: '手动指定',
  cache: '下载缓存',
  profile: '内置配置',
  local: '本机',
  pending: '缺失',
}
</script>
<template>
  <div>
    <PreflightSummary v-if="info.scope === 'train'" :check="info" :workflow-name="flow?.name" />
    <TrainingTimeline v-if="info.timeline" :key="'time-' + info.id" :value="info.timeline" />
    <AccelerationDetails v-if="info.acceleration" :plan="info.acceleration" />
    <OperatorCandidates v-else-if="info.operator_candidates" :states="info.operator_candidates" />
    <RunForecast
      v-if="info.forecast"
      :key="info.id"
      :value="info.forecast"
      :cuda="info.effective?.runtime?.device === 'cuda'"
      :device-bytes="devicePlan.need"
    />
    <PreviousSettings v-if="info.forecast?.previous" :key="info.id" :previous="info.forecast.previous" />
    <div v-if="budgetWarning" class="budget-warning" role="status">
      <AlertTriangle :size="16" aria-hidden="true" />
      <span>
        预估训练需要 {{ budgetWarning.need }}，高于当前预算
        {{ budgetWarning.budget }}。仍可运行，建议先检查卸载和批量。
      </span>
      <button
        v-if="budgetWarning.source"
        class="outline"
        @click="emit('locate', budgetWarning.source, 'runtime.vram_budget_gib')"
      >
        调整预算
      </button>
    </div>
    <p v-if="info.reason" class="error">{{ info.reason }}</p>
    <p v-if="info.state === 'download'">以下文件有缺失，完整模型、目标层和显存检查需要在补齐后进行。</p>
    <div v-if="info.plan && showsPlan" class="totals">
      <span v-if="info.dataset?.slider_mode === 'paired'">
        图片对
        <strong>{{ info.dataset.pairs }} 对</strong>
      </span>
      <span v-else-if="info.dataset?.slider_mode === 'text'">
        不同提示词
        <strong>{{ info.dataset.unique_captions }} 条</strong>
      </span>
      <span v-else>
        图片
        <strong>{{ info.dataset?.image_files }}</strong>
      </span>
      <span>
        每轮更新
        <strong>{{ info.plan.steps_per_epoch }} 步</strong>
      </span>
      <span>
        {{ Number(info.effective?.training?.max_epochs) > 0 ? '目标轮次' : '预计轮次' }}
        <strong>{{ info.plan.total_epochs }}</strong>
      </span>
      <span>
        {{ Number(info.effective?.training?.max_epochs) > 0 ? '折算步数' : '目标步数' }}
        <strong>{{ info.plan.total_steps }} 步</strong>
      </span>
    </div>
    <StagePlan
      v-if="showsPlan && info.plan?.stages?.length"
      :stages="info.plan.stages"
      :multiplier="info.effective?.training?.optimizer === 'prodigy'"
    />
    <SliderSummary v-if="info.dataset?.slider_mode" :info="info" />
    <p v-if="info.dataset?.masked_items">
      {{ info.dataset.masked_items }} 个样本使用蒙版。预览中独立蒙版的低权重区域已压暗，训练原图保持不变。
    </p>
    <p
      v-if="info.dataset?.regularization_examples?.class || info.dataset?.regularization_examples?.preserve"
      class="validation-summary"
    >
      每轮正则化 · 类别图 {{ info.dataset.regularization_examples.class || 0 }} 次 · 保持底模
      {{ info.dataset.regularization_examples.preserve || 0 }} 次
      <template v-if="info.dataset.regularization_examples.preserve">
        · 含保持底模样本的批次多一次前向
      </template>
    </p>
    <div v-if="info.dataset && !info.dataset.slider_mode && !info.examples">
      <h4>
        {{ info.dataset.validation_files ? '全部数据' : '训练数据' }} ·
        {{ info.dataset.image_files }} 张图片
      </h4>
      <p>
        {{ info.dataset.examples_per_subset.length }} 个数据集 ·
        <template v-if="info.plan && showsBatches">每轮 {{ info.plan?.batches }} 批 ·</template>
        {{ info.dataset.unique_captions }} 条不同的文本标签 · 最长
        {{ info.dataset.longest_caption_chars }} 字符
      </p>
      <p v-if="info.dataset.validation_files" class="validation-summary">
        训练 {{ info.dataset.training_files }} 张 · 验证 {{ info.dataset.validation_files }} 张 · 每次验证
        {{ info.dataset.validation_examples }} 张不同图片
      </p>
      <p v-if="info.dataset.duplicate_files" class="caution">
        按图片内容发现 {{ info.dataset.duplicate_files }} 个重复文件。
      </p>
      <details v-if="!info.plan?.by_resolution?.length || !showsBatches">
        <summary>{{ info.dataset.buckets.length }} 个分桶</summary>
        <p v-for="b in info.dataset.buckets" :key="b.width + '-' + b.height">
          {{ b.width }} × {{ b.height }} · {{ megapixels(b.width, b.height) }} · {{ b.examples }} 个样本
        </p>
      </details>
    </div>
    <BatchReport v-if="showsBatches" :info="info" />
    <section v-if="info.examples?.length" class="dataset-preview">
      <div v-if="!info.dataset?.slider_mode" class="preview-overview">
        <strong>{{ info.dataset?.image_files }} 张图片</strong>
        <span v-if="info.dataset?.validation_files">验证 {{ info.dataset.validation_files }} 张</span>
        <span>{{ info.dataset?.examples_per_subset.length }} 个数据集</span>
        <span>{{ info.dataset?.buckets.length }} 个分桶</span>
        <span>{{ info.dataset?.unique_captions }} 条不同的文本标签</span>
      </div>
      <p v-if="info.dataset?.duplicate_files" class="caution">
        按图片内容发现 {{ info.dataset.duplicate_files }} 个重复文件。
      </p>
      <p v-if="info.dataset?.slider_mode === 'paired'">
        左侧负向，右侧正向，按相同尺寸裁剪。显示前 {{ info.examples.length / 2 }} 对。
      </p>
      <p v-else>按数据集顺序显示前 {{ info.examples.length }} 个样本，预览时不会随机丢弃文本标签。</p>
      <div class="preview-grid" :class="{ paired: info.dataset?.slider_mode === 'paired' }">
        <figure v-for="(item, i) in info.examples" :key="i">
          <img :src="'data:image/jpeg;base64,' + item.jpeg" :alt="item.name" />
          <figcaption>
            <strong>
              {{ item.name }}{{ item.flip ? ' · 水平翻转' : '' }}{{ item.alpha_mask ? ' · 蒙版' : '' }}
              {{ item.external_mask ? ' · 独立蒙版' : '' }}
              {{
                item.regularization === 'preserve'
                  ? ' · 保持底模'
                  : item.regularization === 'class'
                    ? ' · 类别图'
                    : ''
              }}
            </strong>
            <small>
              {{ item.size.join(' × ') }} → {{ item.bucket.join(' × ') }} ·
              {{ megapixels(...item.bucket) }}
            </small>
            <small v-if="item.validation">仅用于验证 · 按图片内容去重</small>
            <small v-else>重复 {{ item.repeats }} 次 · 权重 {{ item.weight }}</small>
            <span>{{ item.prompt || '无文本标签' }}</span>
          </figcaption>
        </figure>
      </div>
    </section>
    <template v-if="info.models">
      <h4>
        模型来源
        <small>
          {{ info.models.offline ? '严格离线' : '本地优先' }} · {{ info.models.missing.length }} 个缺件
        </small>
      </h4>
      <div v-if="info.models.missing.length" class="missing-parts">
        <p>{{ info.models.repo }} · {{ info.models.revision }}</p>
        <p v-for="file in info.models.missing" :key="file">
          {{ file }}　{{ bytes(info.models.sizes[file]) }}
        </p>
        共 {{ bytes(info.models.download_bytes) }}，剩余 {{ bytes(info.models.remaining_bytes) }}
      </div>
      <ProjectionStorageLine
        v-if="(info.scope !== 'train' || !info.effective) && info.models.projections"
        :profile="info.models.projections"
        :runtime="info.effective?.runtime"
      />
      <details v-for="(files, name) in info.models.files" :key="name">
        <summary>
          {{ label(String(name)) }}
          <small>
            {{ files.length }} 个文件 ·
            {{ Array.from(new Set(info.models.origins[name].map((o) => origin[o]))).join(' / ') }}
          </small>
        </summary>
        <p v-for="(file, i) in files" :key="file">{{ origin[info.models.origins[name][i]] }}　{{ file }}</p>
      </details>
    </template>
    <template v-if="info.estimates">
      <h4>
        {{ display(info.effective?.components?.base_model) }} ·
        {{ display(info.effective?.components?.adapter) }} ·
        {{ display(info.effective?.runtime?.device) }}
      </h4>
      <p>{{ info.targets }} 个目标投影 · {{ info.estimates.trainable.toLocaleString() }} 个可训练参数</p>
      <TrainingLayers v-if="info.estimates.layer_map" :key="info.id" :plan="info.estimates.layer_map" />
      <p v-if="info.scope === 'plan_preview' && info.estimates.schedule">
        计划预览仅按工作流设置估算。完整预检会核对设备和加速策略。
      </p>
      <MemorySchedule
        v-if="info.estimates.schedule && info.effective?.runtime?.device === 'cuda'"
        :schedule="info.estimates.schedule"
        :profile="info.models?.projections"
        :operators="info.acceleration?.candidates ?? info.operator_candidates"
      />
      <details v-if="devicePlan.need != null" class="memory-estimate">
        <summary>
          预估设备内存 {{ bytes(devicePlan.need) }}
          {{
            info.effective?.runtime?.low_vram
              ? '（极低显存模式，含预留）'
              : devicePlan.live
                ? '（按当前余量规划，含预留）'
                : info.estimates.budget_device_bytes
                  ? '（按预算规划，含预留）'
                  : info.effective?.runtime?.auto_offload
                    ? '（自动卸载前，含预留）'
                    : '（含预留）'
          }}
        </summary>
        <template v-if="info.estimates.budget_device_bytes">
          <p>
            显存预算 {{ bytes(info.estimates.budget_device_bytes) }} · 预计卸载
            {{ devicePlan.blocks }} 层。实际峰值可能超过预算。
          </p>
        </template>
        <p v-if="devicePlan.resident != null && info.estimates.reserve_bytes != null">
          常驻底模 {{ bytes(devicePlan.resident) }} · 训练预留
          {{ bytes(info.estimates.reserve_bytes) }}
          <template v-if="info.estimates.checkpoint_host_bytes">
            · 重算激活占用内存约 {{ bytes(info.estimates.checkpoint_host_bytes) }}
          </template>
        </p>
        <p
          v-if="
            info.estimates.training_device_bytes != null && info.estimates.activation_device_bytes != null
          "
        >
          <template v-if="info.effective?.runtime?.low_vram && info.estimates.update_batch_bytes">
            更新时训练状态约 {{ bytes(info.estimates.training_device_bytes) }}，单组梯度最多
            {{ bytes(info.estimates.update_batch_bytes) }}。所有分组使用同一个全局梯度裁剪系数。
          </template>
          <template v-else>
            预留内含训练状态 {{ bytes(info.estimates.training_device_bytes) }}、激活
            {{ bytes(info.estimates.activation_device_bytes) }} 和临时工作区。
          </template>
        </p>
        <template v-if="info.effective?.runtime?.low_vram">
          <p>
            全部 {{ devicePlan.blocks }} 层按需换入，关闭权重预取和额外激活缓存。 显存估算不含驱动和 CUDA
            上下文，编码、采样的峰值可能不同。
          </p>
          <p v-if="info.estimates.projection_host_bytes">
            另需系统内存存放冻结投影约 {{ bytes(info.estimates.projection_host_bytes) }}、 条件层约
            {{ bytes(info.estimates.conditioning_host_bytes ?? 0) }}、 梯度约
            {{ bytes(info.estimates.gradient_host_bytes ?? 0) }}、 优化器状态约
            {{ bytes(info.estimates.optimizer_host_bytes ?? 0) }}。 请为系统、传输缓冲和缓存留出余量。
          </p>
        </template>
        <p v-else>
          <template v-if="info.effective?.runtime?.auto_offload">启动时会按可用显存调整卸载层数。</template>
          <template v-if="info.estimates.schedule?.checkpoint_eager">
            估算已含免重算的激活和预计预取空间。
          </template>
          <template v-else>可选缓存和预取另按剩余空间安排。</template>
          编码和采样的峰值可能不同。
        </p>
      </details>
      <p
        v-if="String(info.effective?.runtime?.compute_mode ?? 'deterministic') !== 'deterministic'"
        class="caution"
      >
        加速模式下相同种子也可能出现数值差异。需要复现实验时，请从第一次更新开始使用确定性模式。
      </p>
      <p
        v-for="g in info.estimates.layer_map ? [] : info.estimates.groups"
        :key="g.index"
        class="group-estimate"
      >
        <strong>{{ g.index ? '分组 ' + g.index : '调制层' }}</strong>
        · {{ g.targets }} 个投影 · {{ g.trainable.toLocaleString() }} 个参数
        <br />
        Rank {{ g.rank }} · Alpha {{ +g.alpha.toPrecision(6) }} · 基础学习率 {{ g.learning_rate }}
      </p>
    </template>
    <div v-if="info.preview && (info.scope !== 'train' || !info.effective)">
      <h4>输出目录预览</h4>
      <p>{{ info.preview }}</p>
    </div>
  </div>
</template>
<style scoped src="../styles/checkContent.css"></style>
<style scoped>
.caution {
  color: var(--warn);
}
.totals {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px;
  background: var(--panel);
  border-radius: var(--radius-menu);
  padding: 16px;
  overflow-wrap: anywhere;
  font-size: 12px;
  color: var(--muted);
}
.totals strong {
  display: block;
  font-size: 20px;
  font-weight: 600;
  color: var(--fg);
  margin-top: 6px;
}
.totals span:last-child strong {
  color: var(--a);
}
.budget-warning {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin: 8px 0;
  padding: 8px 12px;
  border-radius: var(--radius);
  background: var(--warn-bg);
  color: var(--warn);
  font-size: 13px;
}
.budget-warning span {
  flex: 1 1 200px;
}
.budget-warning button {
  margin-left: auto;
}
.missing-parts {
  border-radius: var(--radius);
  background: var(--warn-bg);
  padding: 6px 12px 12px;
  font-size: 13px;
  color: var(--warn);
}
@media (max-width: 530px) {
  .totals {
    grid-template-columns: 1fr 1fr;
  }
}
</style>
