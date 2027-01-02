<script setup lang="ts">
import { epochRange, stepRange } from '../flow/dataTimeline'
import { engineMessage } from '../i18n/engine.ts'
import { tx, messageMap } from '../i18n/core.ts'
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
import DatasetSummary from './DatasetSummary.vue'
import { checkedDatasets } from '../flow/checkedDatasets'
import { datasetName } from '../library/datasetNames'
import StagePlan from './StagePlan.vue'
import SliderSummary from './SliderSummary.vue'
import TrainingLayers from './TrainingLayers.vue'
import MemorySchedule from './MemorySchedule.vue'

const props = defineProps<{ info: Check; flow?: Workflow }>()
const emit = defineEmits<{ locate: [node: string, field: string] }>()
const datasets = computed(() => checkedDatasets(props.info, props.flow, datasetName))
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

const origin: Record<string, string> = messageMap({
  explicit: '手动指定',
  cache: '下载缓存',
  profile: '内置配置',
  local: '本机',
  pending: '缺失',
})
</script>
<template>
  <div>
    <PreflightSummary
      v-if="info.scope === 'train'"
      :check="info"
      :workflow-name="flow?.name"
      :stages="datasets.rows.map((r) => r.size)"
    />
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
        {{
          tx(
            '预估训练需要 {0}，高于当前预算 {1}。仍可运行，建议先检查卸载和批量。',
            budgetWarning.need,
            budgetWarning.budget,
          )
        }}
      </span>
      <button
        v-if="budgetWarning.source"
        class="outline"
        @click="emit('locate', budgetWarning.source, 'runtime.vram_budget_gib')"
      >
        {{ tx('调整预算') }}
      </button>
    </div>
    <p v-if="info.reason" class="error">{{ engineMessage(info.reason) }}</p>
    <p v-if="info.state === 'download'">
      {{ tx('以下文件有缺失，完整模型、目标层和显存检查需要在补齐后进行。') }}
    </p>
    <div v-if="info.plan && showsPlan" class="totals">
      <span v-if="info.dataset?.slider_mode === 'paired'">
        {{ tx('图片对') }}
        <strong>{{ tx('{0} 对', info.dataset.pairs) }}</strong>
      </span>
      <span v-else-if="info.dataset?.slider_mode === 'text'">
        {{ tx('不同提示词') }}
        <strong>{{ tx('{0} 条', info.dataset.unique_captions) }}</strong>
      </span>
      <span v-else>
        {{ tx('图片') }}
        <strong>{{ info.dataset?.image_files }}</strong>
      </span>
      <span v-if="info.plan.data_stages?.length">
        {{ tx('数据集阶段') }}
        <strong>{{ info.plan.data_stages.length }}</strong>
      </span>
      <span v-else>
        {{ tx('每轮更新') }}
        <strong>{{ tx('{0} 步', info.plan.steps_per_epoch) }}</strong>
      </span>
      <span>
        {{ Number(info.effective?.training?.max_epochs) > 0 ? tx('目标轮次') : tx('预计轮次') }}
        <strong>{{ info.plan.total_epochs }}</strong>
      </span>
      <span>
        {{ Number(info.effective?.training?.max_epochs) > 0 ? tx('折算步数') : tx('目标步数') }}
        <strong>{{ tx('{0} 步', info.plan.total_steps) }}</strong>
      </span>
    </div>
    <DatasetSummary
      v-if="datasets.rows.length || info.dataset?.caption_formats"
      :info="info"
      :rows="datasets.rows"
    />
    <StagePlan
      v-if="showsPlan && info.plan?.stages?.length"
      :stages="info.plan.stages"
      :multiplier="info.effective?.training?.optimizer === 'prodigy'"
    />
    <SliderSummary v-if="info.dataset?.slider_mode" :info="info" />
    <p v-if="info.dataset?.training_shapes !== undefined" class="validation-summary scale-summary">
      <strong>{{ tx('多分辨率') }}</strong>
      <template v-if="info.dataset.slider_mode === 'text'">
        {{ tx('{0} 档噪声尺寸', info.dataset.training_shapes) }}
      </template>
      <template v-else>
        {{
          info.dataset.slider_mode === 'paired'
            ? tx('{0} 对训练图共生成 {1} 份', info.dataset.training_pairs, info.dataset.training_shapes)
            : tx('{0} 张训练图共生成 {1} 份', info.dataset.training_files, info.dataset.training_shapes)
        }}
        {{ tx('（未计翻转和重复）') }}
      </template>
      <template v-if="info.dataset.merged_shapes">
        {{ tx('已合并 {0} 份相同尺寸。', info.dataset.merged_shapes) }}
      </template>
      <template v-if="info.dataset.validation_files">
        {{ tx('验证图只取最大档。') }}
      </template>
    </p>
    <p v-if="info.dataset?.masked_items">
      {{
        tx(
          '{0} 个样本使用蒙版。预览中独立蒙版的低权重区域已压暗，训练原图保持不变。',
          info.dataset.masked_items,
        )
      }}
    </p>
    <p
      v-if="info.dataset?.regularization_examples?.class || info.dataset?.regularization_examples?.preserve"
      class="validation-summary"
    >
      {{
        tx(
          '每轮正则化 · 类别图 {0} 次 · 保持底模 {1} 次',
          info.dataset.regularization_examples.class || 0,
          info.dataset.regularization_examples.preserve || 0,
        )
      }}
      <template v-if="info.dataset.regularization_examples.preserve">
        {{ tx('· 含保持底模样本的批次多一次前向') }}
      </template>
    </p>
    <div v-if="info.dataset && !info.dataset.slider_mode && !info.examples">
      <h4>
        {{
          tx(
            '{0} · {1} 张图片',
            info.dataset.validation_files ? tx('全部数据') : tx('训练数据'),
            info.dataset.image_files,
          )
        }}
      </h4>
      <p>
        {{ tx('{0} 个数据集 ·', info.dataset.examples_per_subset.length) }}
        <template v-if="info.plan && !info.plan.data_stages?.length && showsBatches">
          {{ tx('每轮 {0} 批 ·', info.plan?.batches) }}
        </template>
        {{
          tx(
            '{0} 条不同的文本标签 · 最长 {1} 字符',
            info.dataset.unique_captions,
            info.dataset.longest_caption_chars,
          )
        }}
      </p>
      <p v-if="info.dataset.validation_files" class="validation-summary">
        {{
          tx(
            '训练 {0} 张 · 验证 {1} 张 · 每次验证 {2} 张不同图片',
            info.dataset.training_files,
            info.dataset.validation_files,
            info.dataset.validation_examples,
          )
        }}
      </p>
      <p v-if="info.dataset.duplicate_files" class="caution">
        {{ tx('按图片内容发现 {0} 个重复文件。', info.dataset.duplicate_files) }}
      </p>
      <details v-if="!info.plan?.by_resolution?.length || !showsBatches">
        <summary>{{ tx('{0} 个分桶', info.dataset.buckets.length) }}</summary>
        <p v-for="b in info.dataset.buckets" :key="b.width + '-' + b.height">
          {{
            tx('{0} × {1} · {2} · {3} 个样本', b.width, b.height, megapixels(b.width, b.height), b.examples)
          }}
        </p>
      </details>
    </div>
    <BatchReport v-if="showsBatches" :info="info" :source-names="datasets.sourceNames" />
    <section v-if="info.examples?.length" class="dataset-preview">
      <div v-if="!info.dataset?.slider_mode" class="preview-overview">
        <strong>{{ tx('{0} 张图片', info.dataset?.image_files) }}</strong>
        <span v-if="info.dataset?.validation_files">
          {{ tx('验证 {0} 张', info.dataset.validation_files) }}
        </span>
        <span>{{ tx('{0} 个数据集', info.dataset?.examples_per_subset.length) }}</span>
        <span>{{ tx('{0} 个分桶', info.dataset?.buckets.length) }}</span>
        <span>{{ tx('{0} 条不同的文本标签', info.dataset?.unique_captions) }}</span>
      </div>
      <p v-if="info.dataset?.duplicate_files" class="caution">
        {{ tx('按图片内容发现 {0} 个重复文件。', info.dataset.duplicate_files) }}
      </p>
      <p v-if="info.dataset?.slider_mode === 'paired'">
        {{ tx('左侧负向，右侧正向，按相同尺寸裁剪。显示前 {0} 对。', info.examples.length / 2) }}
      </p>
      <p v-else-if="info.plan?.data_stages?.length">
        {{ tx('各阶段交替预览，最多显示 6 个样本。多长度标签预览第一条。') }}
      </p>
      <p v-else>
        {{ tx('按数据集顺序显示前 {0} 个样本，预览时不会随机丢弃文本标签。', info.examples.length) }}
      </p>
      <div class="preview-grid" :class="{ paired: info.dataset?.slider_mode === 'paired' }">
        <figure v-for="(item, i) in info.examples" :key="i">
          <img :src="'data:image/jpeg;base64,' + item.jpeg" :alt="item.name" />
          <figcaption>
            <small v-if="item.data_start">
              {{
                item.data_by_epoch
                  ? epochRange(item.data_start, item.data_end)
                  : stepRange(item.data_start, item.data_end)
              }}
            </small>
            <small v-if="item.caption_mode">{{ display(item.caption_mode) }}</small>
            <strong>
              {{ item.name }}{{ item.flip ? tx(' · 水平翻转') : ''
              }}{{ item.alpha_mask ? tx(' · 蒙版') : '' }}
              {{ item.external_mask ? tx(' · 独立蒙版') : '' }}
              {{
                item.regularization === 'preserve'
                  ? tx(' · 保持底模')
                  : item.regularization === 'class'
                    ? tx(' · 类别图')
                    : ''
              }}
            </strong>
            <small>
              {{ item.size.join(' × ') }} → {{ item.bucket.join(' × ') }} ·
              {{ megapixels(...item.bucket) }}
            </small>
            <small v-if="item.validation">{{ tx('仅用于验证 · 按图片内容去重') }}</small>
            <small v-else>{{ tx('重复 {0} 次 · 权重 {1}', item.repeats, item.weight) }}</small>
            <span>{{ item.prompt || tx('无文本标签') }}</span>
          </figcaption>
        </figure>
      </div>
    </section>
    <template v-if="info.models">
      <h4>
        {{ tx('模型来源') }}
        <small>
          {{
            tx(
              '{0} · {1} 个缺件',
              info.models.offline ? tx('严格离线') : tx('本地优先'),
              info.models.missing.length,
            )
          }}
        </small>
      </h4>
      <div v-if="info.models.missing.length" class="missing-parts">
        <p>{{ info.models.repo }} · {{ info.models.revision }}</p>
        <p v-for="file in info.models.missing" :key="file">
          {{ file }}　{{ bytes(info.models.sizes[file]) }}
        </p>
        {{ tx('共 {0}，剩余 {1}', bytes(info.models.download_bytes), bytes(info.models.remaining_bytes)) }}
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
            {{
              tx(
                '{0} 个文件 · {1}',
                files.length,
                Array.from(new Set(info.models.origins[name].map((o) => origin[o]))).join(' / '),
              )
            }}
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
      <p>
        {{
          tx('{0} 个目标投影 · {1} 个可训练参数', info.targets, info.estimates.trainable.toLocaleString())
        }}
      </p>
      <TrainingLayers v-if="info.estimates.layer_map" :key="info.id" :plan="info.estimates.layer_map" />
      <p v-if="info.scope === 'plan_preview' && info.estimates.schedule">
        {{ tx('计划预览仅按工作流设置估算。完整预检会核对设备和加速策略。') }}
      </p>
      <MemorySchedule
        v-if="info.estimates.schedule && info.effective?.runtime?.device === 'cuda'"
        :schedule="info.estimates.schedule"
        :profile="info.models?.projections"
        :operators="info.acceleration?.candidates ?? info.operator_candidates"
      />
      <details v-if="devicePlan.need != null" class="memory-estimate">
        <summary>
          {{
            tx(
              '预估设备内存 {0} {1}',
              bytes(devicePlan.need),
              info.effective?.runtime?.low_vram
                ? tx('（极低显存模式，含预留）')
                : devicePlan.live
                  ? tx('（按当前余量规划，含预留）')
                  : info.estimates.budget_device_bytes
                    ? tx('（按预算规划，含预留）')
                    : info.effective?.runtime?.auto_offload
                      ? tx('（自动卸载前，含预留）')
                      : tx('（含预留）'),
            )
          }}
        </summary>
        <template v-if="info.estimates.budget_device_bytes">
          <p>
            {{
              tx(
                '显存预算 {0} · 预计卸载 {1} 层。实际峰值可能超过预算。',
                bytes(info.estimates.budget_device_bytes),
                devicePlan.blocks,
              )
            }}
          </p>
        </template>
        <p v-if="devicePlan.resident != null && info.estimates.reserve_bytes != null">
          {{
            tx(
              '常驻底模 {0} · 训练预留 {1}',
              bytes(devicePlan.resident),
              bytes(info.estimates.reserve_bytes),
            )
          }}
          <template v-if="info.estimates.checkpoint_host_bytes">
            {{ tx('· 重算激活占用内存约 {0}', bytes(info.estimates.checkpoint_host_bytes)) }}
          </template>
        </p>
        <p
          v-if="
            info.estimates.training_device_bytes != null && info.estimates.activation_device_bytes != null
          "
        >
          <template v-if="info.effective?.runtime?.low_vram && info.estimates.update_batch_bytes">
            {{
              tx(
                '更新时训练状态约 {0}，单组梯度最多 {1}。所有分组使用同一个全局梯度裁剪系数。',
                bytes(info.estimates.training_device_bytes),
                bytes(info.estimates.update_batch_bytes),
              )
            }}
          </template>
          <template v-else>
            {{
              tx(
                '预留内含训练状态 {0}、激活 {1} 和临时工作区。',
                bytes(info.estimates.training_device_bytes),
                bytes(info.estimates.activation_device_bytes),
              )
            }}
          </template>
        </p>
        <template v-if="info.effective?.runtime?.low_vram">
          <p>
            {{
              tx(
                '全部 {0} 层按需换入，关闭权重预取和额外激活缓存。 显存估算不含驱动和 CUDA 上下文，编码、采样的峰值可能不同。',
                devicePlan.blocks,
              )
            }}
          </p>
          <p v-if="info.estimates.projection_host_bytes">
            {{
              tx(
                '另需系统内存存放冻结投影约 {0}、 条件层约 {1}、 梯度约 {2}、 优化器状态约 {3}。 请为系统、传输缓冲和缓存留出余量。',
                bytes(info.estimates.projection_host_bytes),
                bytes(info.estimates.conditioning_host_bytes ?? 0),
                bytes(info.estimates.gradient_host_bytes ?? 0),
                bytes(info.estimates.optimizer_host_bytes ?? 0),
              )
            }}
          </p>
        </template>
        <p v-else>
          <template v-if="info.effective?.runtime?.auto_offload">
            {{ tx('启动时会按可用显存调整卸载层数。') }}
          </template>
          <template v-if="info.estimates.schedule?.checkpoint_eager">
            {{ tx('估算已含免重算的激活和预计预取空间。') }}
          </template>
          <template v-else>{{ tx('可选缓存和预取另按剩余空间安排。') }}</template>
          {{ tx('编码和采样的峰值可能不同。') }}
        </p>
      </details>
      <p
        v-if="String(info.effective?.runtime?.compute_mode ?? 'deterministic') !== 'deterministic'"
        class="caution"
      >
        {{ tx('加速模式下相同种子也可能出现数值差异。需要复现实验时，请从第一次更新开始使用确定性模式。') }}
      </p>
      <p
        v-for="g in info.estimates.layer_map ? [] : info.estimates.groups"
        :key="g.index"
        class="group-estimate"
      >
        <strong>{{ g.index ? tx('分组 {0}', g.index) : tx('调制层') }}</strong>
        {{ tx('· {0} 个投影 · {1} 个参数', g.targets, g.trainable.toLocaleString()) }}
        <br />
        {{ tx('Rank {0} · Alpha {1} · 基础学习率 {2}', g.rank, +g.alpha.toPrecision(6), g.learning_rate) }}
      </p>
    </template>
    <div v-if="info.preview && (info.scope !== 'train' || !info.effective)">
      <h4>{{ tx('输出目录预览') }}</h4>
      <p>{{ info.preview }}</p>
    </div>
  </div>
</template>
<style scoped src="../styles/checkContent.css"></style>
<style scoped>
.scale-summary strong {
  margin-inline-end: 0.5em;
}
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
