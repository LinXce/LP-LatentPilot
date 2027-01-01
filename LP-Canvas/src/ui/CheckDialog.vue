<script setup lang="ts">
defineProps<{ parameterMode?: boolean }>()
import { computed, ref, useId, watch } from 'vue'
import { placementKeys } from '../flow/conditional'
import { busy, canSubmit, issue, lost, paused, pending } from '../run/state'
import { usePreflightSubmit } from './usePreflightSubmit'
import { attention, focusSetting, prepareOpen } from './setup'
import PreflightSummary from './PreflightSummary.vue'
import RunForecast from './RunForecast.vue'
import EngineVersionReview from './EngineVersionReview.vue'
import {
  ListPlus,
  CircleCheck,
  AlertTriangle,
  FileOutput,
  LoaderCircle,
  ArrowUpRight,
  CloudDownload,
} from '@lucide/vue'
import BatchReport from './BatchReport.vue'
import CheckProgress from './CheckProgress.vue'
import Modal from './Modal.vue'
import { check as info, checkIntent, dismiss, bytes, checkedFlow, engineReview } from '../flow/preflight'
import { saveText } from '../flow/editor'
import { dataSearchTerm } from '../flow/dataNames'
import { label, display, megapixels } from '../flow/labels'
import { specs } from '../client'
const noticeId = useId()
const { approved, expired, notice, submit, repeat } = usePreflightSubmit()
const budgetWarning = computed(() => {
  const estimate = info.value?.estimates
  if (
    !estimate?.budget_device_bytes ||
    !estimate.estimated_device_bytes ||
    estimate.estimated_device_bytes <= estimate.budget_device_bytes
  )
    return
  const owner = info.value?.sources?.['runtime.vram_budget_gib']
  return {
    need: bytes(estimate.estimated_device_bytes),
    budget: bytes(estimate.budget_device_bytes),
    source: checkedFlow.value?.nodes.find((n) => n.id === owner)?.id,
  }
})
const otherIssues = computed(() => {
  const error = info.value?.error
  if (!error || info.value?.scope !== 'train') return []
  return attention.value.filter(
    ({ row, issue }) =>
      row.node.id !== error.node ||
      (error.field
        ? issue.field !== error.field
        : error.port
          ? issue.port !== error.port
          : issue.message !== error.message),
  )
})
function prepare() {
  dismiss()
  prepareOpen.value = true
}
const which = computed(() => {
  const w = checkedFlow.value
  const tasks = w?.nodes.filter((n) => n.kind === 'train') ?? []
  return tasks.length > 1
    ? tasks.find((n) => n.id === w?.target)?.label ||
        '训练 ' + (tasks.findIndex((n) => n.id === w?.target) + 1)
    : ''
})
const checkingToRun = computed(() => checkIntent.value === 'run' && info.value?.state === 'checking')
const heading = computed(() =>
  checkingToRun.value
    ? '预检并运行'
    : info.value?.scope === 'statistics'
      ? '数据集统计'
      : info.value?.scope === 'plan_preview'
        ? '训练计划预览'
        : info.value?.scope === 'preview'
          ? '预处理预览'
          : info.value?.scope === 'model'
            ? '模型检查'
            : info.value?.scope === 'dataset'
              ? '数据集检查'
              : '训练预检',
)
const stateText = {
  checking: '正在读取本地文件',
  ready: '检查通过',
  failed: '需要调整',
  blocked: '无法继续',
  download: '需要补齐模型',
}
const origin: Record<string, string> = {
  explicit: '手动指定',
  cache: '下载缓存',
  profile: '内置配置',
  local: '本机',
  pending: '缺失',
}
const tab = ref('概览'),
  filter = ref('')
function showParameters(defaultsOnly: boolean) {
  tab.value = '生效参数'
  filter.value = defaultsOnly ? '引擎默认' : ''
}
watch(
  () => engineReview.value?.reviewDefaults,
  (review) => {
    if (review && info.value?.native) showParameters(true)
  },
  { immediate: true },
)
const fields = computed(() => {
  const cfg = info.value?.effective
  if (!cfg) return []
  const query = filter.value.toLowerCase()
  const term = dataSearchTerm(query)
  return Object.entries(info.value?.sources || {})
    .filter(
      ([k]) =>
        k.includes('.') &&
        k.split('.').length === 2 &&
        k !== (Number(cfg.training?.max_epochs) > 0 ? 'training.max_steps' : 'training.max_epochs'),
    )
    .map(([k, src]) => {
      const [group, sub] = k.split('.')
      const value = cfg[group]?.[sub]
      if (cfg.runtime?.low_vram && placementKeys.includes(k)) {
        const count = info.value?.estimates?.offloaded_blocks
        const text =
          k === 'runtime.offload_blocks'
            ? count != null
              ? String(count)
              : '全部'
            : k === 'runtime.text_reserve_gib' ||
                k === 'runtime.train_reserve_gib' ||
                k === 'runtime.vram_budget_gib'
              ? '不使用'
              : String(value)
        return {
          key: k,
          src: info.value?.sources?.['runtime.low_vram'] ?? 'default',
          name: '显存优先',
          text,
          field: 'runtime.low_vram',
        }
      }
      const name =
        src === 'default'
          ? '引擎默认'
          : src === 'service'
            ? '本机服务'
            : (specs.value[checkedFlow.value?.nodes.find((n) => n.id === src)?.kind || '']?.title ?? src)
      const text = Array.isArray(value) ? JSON.stringify(value) : String(value ?? '')
      return { key: k, src, name, text, field: k }
    })
    .filter((x) =>
      query === '引擎默认'
        ? x.name === query
        : (label(x.key) + x.key + x.name).toLowerCase().includes(term) ||
          x.text.toLowerCase().includes(query),
    )
})
function locate(id?: string, field?: string) {
  if (id) {
    dismiss()
    focusSetting(id, field)
  }
}
function saveNative() {
  saveText((checkedFlow.value?.name || 'train') + '.toml', info.value!.native!)
}
</script>
<template>
  <Modal
    v-if="info"
    :title="heading"
    :close-locked="busy"
    class="check"
    :class="{ 'data-check': info.scope === 'preview' }"
    @close="dismiss"
  >
    <template #heading>
      <span class="check-tag" :class="info.state" role="status">
        <component
          :is="
            info.state === 'checking'
              ? LoaderCircle
              : info.state === 'ready'
                ? CircleCheck
                : info.state === 'download'
                  ? CloudDownload
                  : AlertTriangle
          "
          :size="15"
        />
        {{ stateText[info.state] }}
      </span>
    </template>
    <template v-if="info.state === 'checking'">
      <p v-if="checkingToRun" class="run-hint">检查通过后自动加入训练队列。关闭预检弹窗可取消本次运行。</p>
      <CheckProgress :progress="info.progress" />
    </template>
    <template v-else-if="info.error">
      <p class="error">{{ info.error.message }}</p>
      <p v-if="info.guidance" class="recovery-tip">
        <strong>{{ info.guidance.title }}</strong>
        {{ info.guidance.help }}
      </p>
      <button v-if="info.error.node" class="outline" @click="locate(info.error.node, info.error.field)">
        定位{{ info.error.field ? label(info.error.field) : '节点' }}
        <ArrowUpRight :size="15" />
      </button>
      <div v-if="otherIssues.length" class="other-issues">
        <h4>当前分支还需核对</h4>
        <button
          v-for="({ row, issue: item }, i) in otherIssues"
          :key="i"
          @click="locate(row.node.id, item.field)"
        >
          <span>{{ row.title }} · {{ item.message }}</span>
          <ArrowUpRight :size="14" />
        </button>
      </div>
      <button v-if="info.scope === 'train'" class="prepare-all" @click="prepare">打开训练准备</button>
    </template>
    <template v-else>
      <p v-if="which && info.scope === 'train'">
        本次只执行　
        <strong>{{ which }}</strong>
      </p>
      <EngineVersionReview
        v-if="engineReview"
        :key="info.id"
        :expired="expired"
        :multiple="!!which"
        :filtered="info.native ? tab === '生效参数' && filter === '引擎默认' : undefined"
        @parameters="showParameters"
      />
      <p v-if="info.initial" class="starting-mode">
        <template v-if="info.initial.mode === 'weights'">
          {{ info.initial.origin?.ema ? 'EMA ' : '' }}权重初始化 · 从第 0 步开始，重新创建优化器
        </template>
        <template v-else-if="info.start_step != null">
          完整续训 · 已完成 {{ info.start_step }} 步，下一步 {{ info.start_step + 1 }}，总目标
          {{ info.plan?.total_steps }} 步
        </template>
        <template v-else>完整续训 · 补齐模型后再核验恢复进度</template>
      </p>
      <div v-if="info.native" class="tabs">
        <button
          v-for="t in ['概览', '生效参数', '原生 TOML']"
          :key="t"
          :class="{ selected: tab === t }"
          @click="tab = t"
        >
          {{ t }}
        </button>
      </div>
      <div v-if="tab === '概览'">
        <PreflightSummary v-if="info.scope === 'train'" />
        <RunForecast
          v-if="info.forecast"
          :key="info.id"
          :value="info.forecast"
          :cuda="info.effective?.runtime?.device === 'cuda'"
          :device-bytes="info.estimates?.estimated_device_bytes"
        />
        <div v-if="budgetWarning" class="budget-warning" role="status">
          <AlertTriangle :size="16" aria-hidden="true" />
          <span>
            预估训练需要 {{ budgetWarning.need }}，高于当前预算
            {{ budgetWarning.budget }}。仍可运行，建议先检查卸载和批量。
          </span>
          <button
            v-if="budgetWarning.source"
            class="outline"
            @click="locate(budgetWarning.source, 'runtime.vram_budget_gib')"
          >
            调整预算
          </button>
        </div>
        <p v-if="info.reason" class="error">{{ info.reason }}</p>
        <p v-if="info.state === 'download'">以下文件有缺失，完整模型、目标层和显存检查需要在补齐后进行。</p>
        <div v-if="info.plan && ['train', 'plan_preview'].includes(info.scope)" class="totals">
          <span>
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
        <div v-if="info.dataset && !info.examples">
          <h4>
            {{ info.dataset.validation_files ? '全部数据' : '训练数据' }} ·
            {{ info.dataset.image_files }} 张图片
          </h4>
          <p>
            {{ info.dataset.examples_per_subset.length }} 个数据集 ·
            <template v-if="info.plan && ['train', 'statistics', 'plan_preview'].includes(info.scope)">
              每轮 {{ info.plan?.batches }} 批 ·
            </template>
            {{ info.dataset.unique_captions }} 条不同的文本标签 · 最长
            {{ info.dataset.longest_caption_chars }} 字符
          </p>
          <p v-if="info.dataset.validation_files" class="validation-summary">
            训练 {{ info.dataset.training_files }} 张 · 验证 {{ info.dataset.validation_files }} 张 ·
            每次验证 {{ info.dataset.validation_examples }} 张不同图片
          </p>
          <p v-if="info.dataset.duplicate_files" class="caution">
            按图片内容发现 {{ info.dataset.duplicate_files }} 个重复文件。
          </p>
          <details>
            <summary>{{ info.dataset.buckets.length }} 个分桶</summary>
            <p v-for="b in info.dataset.buckets" :key="b.width + '-' + b.height">
              {{ b.width }} × {{ b.height }} · {{ megapixels(b.width, b.height) }} · {{ b.examples }} 个样本
            </p>
          </details>
        </div>
        <BatchReport v-if="['train', 'plan_preview', 'statistics'].includes(info.scope)" :info="info" />
        <section v-if="info.examples?.length" class="dataset-preview">
          <div class="preview-overview">
            <strong>{{ info.dataset?.image_files }} 张图片</strong>
            <span v-if="info.dataset?.validation_files">验证 {{ info.dataset.validation_files }} 张</span>
            <span>{{ info.dataset?.examples_per_subset.length }} 个数据集</span>
            <span>{{ info.dataset?.buckets.length }} 个分桶</span>
            <span>{{ info.dataset?.unique_captions }} 条不同的文本标签</span>
          </div>
          <p v-if="info.dataset?.duplicate_files" class="caution">
            按图片内容发现 {{ info.dataset.duplicate_files }} 个重复文件。
          </p>
          <p>按数据集顺序显示前 {{ info.examples.length }} 个样本，预览时不会随机丢弃文本标签。</p>
          <div class="preview-grid">
            <figure v-for="(item, i) in info.examples" :key="i">
              <img :src="'data:image/jpeg;base64,' + item.jpeg" :alt="item.name" />
              <figcaption>
                <strong>
                  {{ item.name }}{{ item.flip ? ' · 水平翻转' : '' }}{{ item.alpha_mask ? ' · 蒙版' : '' }}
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
          <details v-for="(files, name) in info.models.files" :key="name">
            <summary>
              {{ label(String(name)) }}
              <small>
                {{ files.length }} 个文件 ·
                {{ Array.from(new Set(info.models.origins[name].map((o) => origin[o]))).join(' / ') }}
              </small>
            </summary>
            <p v-for="(file, i) in files" :key="file">
              {{ origin[info.models.origins[name][i]] }}　{{ file }}
            </p>
          </details>
        </template>
        <template v-if="info.estimates">
          <h4>
            {{ display(info.effective?.components?.base_model) }} ·
            {{ display(info.effective?.components?.adapter) }} ·
            {{ display(info.effective?.runtime?.device) }}
          </h4>
          <p>
            {{ info.targets }} 个目标投影 · {{ info.estimates.trainable.toLocaleString() }} 个可训练参数
          </p>
          <details v-if="info.estimates.estimated_device_bytes != null" class="memory-estimate">
            <summary>
              预估设备内存 {{ bytes(info.estimates.estimated_device_bytes) }}
              {{
                info.effective?.runtime?.low_vram
                  ? '（显存优先，含预留）'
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
                {{ info.estimates.offloaded_blocks }} 层。实际峰值可能超过预算。
              </p>
            </template>
            <p v-if="info.estimates.resident_model_bytes != null && info.estimates.reserve_bytes != null">
              常驻底模 {{ bytes(info.estimates.resident_model_bytes) }} · 训练预留
              {{ bytes(info.estimates.reserve_bytes) }}
              <template v-if="info.estimates.checkpoint_host_bytes">
                · 重算激活占用内存约 {{ bytes(info.estimates.checkpoint_host_bytes) }}
              </template>
            </p>
            <p
              v-if="
                info.estimates.training_device_bytes != null &&
                info.estimates.activation_device_bytes != null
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
                全部 {{ info.estimates.offloaded_blocks }} 层按需换入，关闭权重预取和额外激活缓存。
                显存估算不含驱动和 CUDA 上下文，编码、采样的峰值可能不同。
              </p>
              <p v-if="info.estimates.projection_host_bytes">
                另需系统内存存放冻结投影约 {{ bytes(info.estimates.projection_host_bytes) }}、 条件层约
                {{ bytes(info.estimates.conditioning_host_bytes ?? 0) }}、 梯度约
                {{ bytes(info.estimates.gradient_host_bytes ?? 0) }}、 优化器状态约
                {{ bytes(info.estimates.optimizer_host_bytes ?? 0) }}。 请为系统、传输缓冲和缓存留出余量。
              </p>
            </template>
            <p v-else>
              <template v-if="info.effective?.runtime?.auto_offload">
                启动时会按可用显存调整卸载层数。
              </template>
              可选缓存和预取另按剩余空间安排。编码和采样的峰值可能不同。
            </p>
          </details>
          <p
            v-if="String(info.effective?.runtime?.compute_mode ?? 'deterministic') !== 'deterministic'"
            class="caution"
          >
            加速模式下相同种子也可能出现数值差异。需要复现实验时，请从第一次更新开始使用确定性模式。
          </p>
          <p v-for="g in info.estimates.groups" :key="g.index" class="group-estimate">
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
      <div v-else-if="tab === '生效参数'">
        <input v-model="filter" aria-label="筛选生效参数" placeholder="筛选参数、原生字段或来源" />
        <p>引擎解析后的值与来源。概览按当前数据集和批次换算训练进度。</p>
        <div v-for="f in fields" :key="f.key" class="source-row">
          <span>
            {{ label(f.key) }}
            <small>{{ f.key }}</small>
          </span>
          <span>{{ f.text || '—' }}</span>
          <button :disabled="['default', 'service'].includes(f.src)" @click="locate(f.src, f.field)">
            {{ f.name }}
          </button>
        </div>
      </div>
      <div v-else>
        <p>含本机绝对路径与提示词。导出前请确认分享范围。</p>
        <pre>{{ info.native }}</pre>
      </div>
    </template>
    <label
      class="authorize"
      v-if="!expired && info.scope === 'train' && info.state === 'download' && info.models"
    >
      <input type="checkbox" :disabled="busy" v-model="approved" />
      我允许本次从 Hugging Face 下载上面列出的 {{ info.models.missing.length }} 个缺件（共
      {{ bytes(info.models.download_bytes) }}）。清单扩大时重新确认。
    </label>
    <p v-if="issue" class="error">{{ issue }}</p>
    <template #footer>
      <div v-if="notice" class="queue-notice" :id="noticeId" role="status">
        <AlertTriangle v-if="lost || paused || expired || pending" :size="16" aria-hidden="true" />
        <ListPlus v-else :size="16" aria-hidden="true" />
        <span>{{ notice }}</span>
      </div>
      <button v-if="info.native" class="outline" @click="saveNative">
        <FileOutput :size="15" />
        导出 TOML
      </button>
      <div class="grow" />
      <button class="outline" :disabled="busy" @click="dismiss">
        {{ checkingToRun ? '取消运行' : parameterMode ? '返回训练面板' : '返回画布' }}
      </button>
      <p v-if="!canSubmit && info.scope === 'train'" class="warning">服务缺少训练控制能力，请检查版本。</p>
      <button v-if="expired && canSubmit" class="primary" :disabled="busy || !!pending" @click="repeat">
        重新预检
      </button>
      <button
        v-else-if="canSubmit && info.scope === 'train' && info.state === 'download'"
        class="primary"
        :disabled="!approved || busy || !!pending"
        :aria-describedby="notice ? noticeId : undefined"
        @click="submit"
      >
        <CloudDownload :size="16" />
        {{ busy ? '正在提交' : '排队补齐并训练' }}
      </button>
      <button
        v-else-if="canSubmit && info.scope === 'train' && info.state === 'ready'"
        class="primary"
        :disabled="busy || !!pending"
        :aria-describedby="notice ? noticeId : undefined"
        @click="submit"
      >
        <ListPlus :size="16" />
        {{ busy ? '正在提交' : '排队运行' + (which ? ' ' + which : '') }}
      </button>
    </template>
  </Modal>
</template>
<style scoped>
.recovery-tip {
  padding: 10px 12px;
  background: var(--raised);
  border-left: 3px solid var(--a);
  line-height: 1.6;
}
.recovery-tip strong {
  display: block;
  color: var(--a);
}
.other-issues {
  display: grid;
  gap: 4px;
}
.other-issues h4 {
  margin: 18px 0 5px;
}
.other-issues button {
  justify-content: space-between;
  text-align: left;
  white-space: normal;
  background: var(--raised);
  font-size: 13px;
  overflow-wrap: anywhere;
}
.other-issues button svg {
  flex: none;
  color: var(--a);
}
.prepare-all {
  color: var(--a);
  margin-top: 12px;
}
.queue-notice {
  display: flex;
  flex: 0 0 100%;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  color: var(--fg);
  line-height: 1.65;
}
.queue-notice svg {
  flex: none;
  color: var(--warn);
}
.authorize {
  display: flex;
  gap: 8px;
  align-items: flex-start;
  font-size: 13px;
  color: var(--warn);
  margin-top: 16px;
}

.check-tag {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--a);
  font-size: 13px;
  padding: 5px 8px;
}
.check-tag.failed,
.check-tag.blocked {
  color: var(--error);
}
.check-tag.download,
.caution {
  color: var(--warn);
}
.check-tag.checking :deep(svg) {
  animation: spin 1.8s linear infinite;
}
@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}
.totals {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 10px;
  background: var(--deep);
  border: 1px solid var(--line);
  padding: 16px 20px;
  font-size: 12px;
  color: var(--muted);
}
.totals strong {
  display: block;
  font-size: 19px;
  font-weight: 600;
  color: var(--fg);
  margin-top: 6px;
}
.totals span:last-child strong {
  color: var(--a);
}
h4 {
  font-size: 14px;
  margin: 20px 0 6px;
  font-weight: 600;
}
small {
  color: var(--muted);
  font-size: 12px;
  font-weight: 400;
  margin-left: 8px;
}
details {
  border-bottom: 1px solid var(--line);
  font-size: 13px;
}
summary {
  cursor: pointer;
  padding: 8px 0;
  color: var(--fg);
}
summary::marker {
  color: var(--sub);
}
.budget-warning {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin: 8px 0;
  padding: 8px 12px;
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
  background: var(--warn-bg);
  padding: 6px 12px 12px;
  font-size: 13px;
  color: var(--warn);
}
.source-row {
  display: grid;
  align-items: center;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(90px, auto);
  font-size: 13px;
  padding: 8px 0;
  border-bottom: 1px solid var(--line);
  overflow-wrap: anywhere;
  gap: 11px;
}
.source-row small {
  margin: 3px 0 0;
  display: block;
}
.source-row button {
  font-size: 12px;
  color: var(--a);
}
.source-row button:disabled {
  color: var(--muted);
  opacity: 1;
}
@media (max-width: 530px) {
  .totals {
    grid-template-columns: 1fr 1fr;
  }
  .source-row {
    grid-template-columns: 1fr;
  }
}
</style>
