<script setup lang="ts">
import { computed, ref, onMounted, useId, watch } from 'vue'
import { activeCount, busy, canSubmit, enqueue, issue, lost, paused, pending, refresh } from '../run/state'
import {
  ListPlus,
  CircleCheck,
  AlertTriangle,
  Download,
  LoaderCircle,
  ArrowUpRight,
  CloudDownload,
} from '@lucide/vue'
import BatchReport from './BatchReport.vue'
import Modal from './Modal.vue'
import { check as info, dismiss, bytes, checkedFlow } from '../flow/preflight'
import { download, jump } from '../flow/editor'
import { label, display } from '../flow/labels'
import { specs } from '../client'
onMounted(() => (issue.value = ''))
const noticeId = useId()
const readyToQueue = computed(
  () =>
    canSubmit.value &&
    info.value?.scope === 'train' &&
    (info.value.state === 'ready' || info.value.state === 'download'),
)
// A long preflight may outlast the original task. Refresh once when the result
// becomes actionable, sharing the regular monitor and its in-flight request.
watch(
  readyToQueue,
  (ready) => {
    if (ready) void refresh()
  },
  { immediate: true },
)
const notice = computed(() => {
  if (!readyToQueue.value) return ''
  if (lost.value) return '暂时无法确认队列状态。请检查本机服务。'
  const count = activeCount.value ? `已有 ${activeCount.value} 个未完成的任务。` : ''
  if (paused.value) return count + '队列已暂停。本次提交会排队，恢复队列后才会开始。'
  return count ? count + '本次提交会加入队列。' : ''
})
const which = computed(() => {
  const w = checkedFlow.value
  const tasks = w?.nodes.filter((n) => n.kind === 'train') ?? []
  return tasks.length > 1
    ? tasks.find((n) => n.id === w?.target)?.label ||
        '训练 ' + (tasks.findIndex((n) => n.id === w?.target) + 1)
    : ''
})
const heading = computed(() =>
  info.value?.scope === 'statistics'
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
const approved = ref(false)
const tab = ref('概览'),
  filter = ref('')
const fields = computed(() => {
  const cfg = info.value?.effective
  if (!cfg) return []
  return Object.entries(info.value?.sources || {})
    .filter(([k]) => k.includes('.') && k.split('.').length === 2)
    .map(([k, src]) => {
      const [group, sub] = k.split('.')
      const value = cfg[group]?.[sub]
      const name =
        src === 'default'
          ? '引擎默认'
          : src === 'service'
            ? '本机服务'
            : (specs.value[checkedFlow.value?.nodes.find((n) => n.id === src)?.kind || '']?.title ?? src)
      const text = Array.isArray(value) ? JSON.stringify(value) : String(value ?? '')
      return { key: k, src, name, text }
    })
    .filter((x) =>
      (label(x.key) + x.key + x.name + x.text).toLowerCase().includes(filter.value.toLowerCase()),
    )
})
function locate(id?: string, field?: string) {
  if (id) {
    dismiss()
    jump(id, field)
  }
}
function saveNative() {
  download((checkedFlow.value?.name || 'train') + '.toml', info.value!.native!)
}
</script>
<template>
  <Modal
    v-if="info"
    :title="heading"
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
      <p>只读扫描图像、字幕和模型。首次校验需要读取完整权重文件。</p>
      <progress v-if="info.progress" :value="info.progress.bytes" :max="info.progress.total"></progress>
      <progress v-else />
      <p v-if="info.progress">
        {{ info.progress.file }} · {{ bytes(info.progress.bytes) }} / {{ bytes(info.progress.total) }}
      </p>
    </template>
    <template v-else-if="info.error">
      <p class="error">{{ info.error.message }}</p>
      <button v-if="info.error.node" class="outline" @click="locate(info.error.node, info.error.field)">
        定位{{ info.error.field ? label(info.error.field) : '节点' }}
        <ArrowUpRight :size="15" />
      </button>
    </template>
    <template v-else>
      <p v-if="which && info.scope === 'train'">
        本次只执行　
        <strong>{{ which }}</strong>
      </p>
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
            目标轮次
            <strong>{{ info.plan.total_epochs }}</strong>
          </span>
          <span>
            总更新
            <strong>{{ info.plan.total_steps }} 步</strong>
          </span>
        </div>
        <div v-if="info.dataset && !info.examples">
          <h4>
            {{ info.dataset.validation_files ? '全部数据' : '训练数据' }} ·
            {{ info.dataset.image_files }} 张图片
          </h4>
          <p>
            {{ info.dataset.examples_per_subset.length }} 个子集 ·
            <template v-if="info.plan && ['train', 'statistics', 'plan_preview'].includes(info.scope)">
              每轮 {{ info.plan?.batches }} 批 ·
            </template>
            {{ info.dataset.unique_captions }} 条不同字幕 · 最长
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
              {{ b.width }} × {{ b.height }}　{{ b.examples }} 个样本
            </p>
          </details>
        </div>
        <BatchReport v-if="['train', 'plan_preview', 'statistics'].includes(info.scope)" :info="info" />
        <section v-if="info.examples?.length" class="dataset-preview">
          <div class="preview-overview">
            <strong>{{ info.dataset?.image_files }} 张图片</strong>
            <span v-if="info.dataset?.validation_files">验证 {{ info.dataset.validation_files }} 张</span>
            <span>{{ info.dataset?.examples_per_subset.length }} 个子集</span>
            <span>{{ info.dataset?.buckets.length }} 个分桶</span>
            <span>{{ info.dataset?.unique_captions }} 条不同字幕</span>
          </div>
          <p v-if="info.dataset?.duplicate_files" class="caution">
            按图片内容发现 {{ info.dataset.duplicate_files }} 个重复文件。
          </p>
          <p>按数据集顺序显示前 {{ info.examples.length }} 个样本，尚未应用训练时的随机字幕丢弃。</p>
          <div class="preview-grid">
            <figure v-for="(item, i) in info.examples" :key="i">
              <img :src="'data:image/jpeg;base64,' + item.jpeg" :alt="item.name" />
              <figcaption>
                <strong>
                  {{ item.name }}{{ item.flip ? ' · 水平翻转' : '' }}{{ item.alpha_mask ? ' · 蒙版' : '' }}
                </strong>
                <small>{{ item.size.join(' × ') }} → {{ item.bucket.join(' × ') }}</small>
                <small v-if="item.validation">仅用于验证 · 按图片内容去重</small>
                <small v-else>重复 {{ item.repeats }} 次 · 权重 {{ item.weight }}</small>
                <span>{{ item.prompt || '空字幕' }}</span>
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
              {{ info.effective?.runtime?.auto_offload ? '（自动卸载前，含预留）' : '（含预留）' }}
            </summary>
            <p v-if="info.estimates.resident_model_bytes != null && info.estimates.reserve_bytes != null">
              常驻底模 {{ bytes(info.estimates.resident_model_bytes) }} · 训练预留
              {{ bytes(info.estimates.reserve_bytes) }}
              <template v-if="info.estimates.checkpoint_host_bytes">
                · 另外占用主存约 {{ bytes(info.estimates.checkpoint_host_bytes) }}
              </template>
            </p>
            <p
              v-if="
                info.estimates.training_device_bytes != null &&
                info.estimates.activation_device_bytes != null
              "
            >
              预留内含训练状态 {{ bytes(info.estimates.training_device_bytes) }}、激活
              {{ bytes(info.estimates.activation_device_bytes) }} 和临时工作区。
            </p>
            <p>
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
        <div v-if="info.preview">
          <h4>输出目录预览</h4>
          <p>{{ info.preview }}</p>
        </div>
      </div>
      <div v-else-if="tab === '生效参数'">
        <input v-model="filter" aria-label="筛选生效参数" placeholder="筛选参数、原生字段或来源" />
        <p>引擎解析后的值与来源。步数和轮次同时显示时，以概览中的总更新为准。</p>
        <div v-for="f in fields" :key="f.key" class="source-row">
          <span>
            {{ label(f.key) }}
            <small>{{ f.key }}</small>
          </span>
          <span>{{ f.text || '—' }}</span>
          <button :disabled="['default', 'service'].includes(f.src)" @click="locate(f.src, f.key)">
            {{ f.name }}
          </button>
        </div>
      </div>
      <div v-else>
        <p>含本机绝对路径与提示词。导出前请确认分享范围。</p>
        <pre>{{ info.native }}</pre>
      </div>
    </template>
    <label class="authorize" v-if="info.scope === 'train' && info.state === 'download' && info.models">
      <input type="checkbox" v-model="approved" />
      我允许本次从 Hugging Face 下载上面列出的 {{ info.models.missing.length }} 个缺件（共
      {{ bytes(info.models.download_bytes) }}）。清单扩大时重新确认。
    </label>
    <p v-if="issue" class="error">{{ issue }}</p>
    <template #footer>
      <div v-if="notice" class="queue-notice" :id="noticeId" role="status">
        <AlertTriangle v-if="lost || paused" :size="16" aria-hidden="true" />
        <ListPlus v-else :size="16" aria-hidden="true" />
        <span>{{ notice }}</span>
      </div>
      <button v-if="info.native" class="outline" @click="saveNative">
        <Download :size="15" />
        导出 TOML
      </button>
      <div class="grow" />
      <button class="outline" :disabled="busy" @click="dismiss">返回画布</button>
      <p v-if="!canSubmit && info.scope === 'train'" class="warning">服务缺少训练控制能力，请检查版本。</p>
      <button
        v-if="canSubmit && info.scope === 'train' && info.state === 'download'"
        class="primary"
        :disabled="!approved || busy || !!pending"
        :aria-describedby="notice ? noticeId : undefined"
        @click="enqueue(true)"
      >
        <CloudDownload :size="16" />
        排队补齐并训练
      </button>
      <button
        v-if="canSubmit && info.scope === 'train' && info.state === 'ready'"
        class="primary"
        :disabled="busy || !!pending"
        :aria-describedby="notice ? noticeId : undefined"
        @click="enqueue()"
      >
        <ListPlus :size="16" />
        {{ busy ? '正在提交' : '排队运行' + (which ? ' ' + which : '') }}
      </button>
    </template>
  </Modal>
</template>
<style scoped>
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
progress {
  accent-color: var(--a);
  width: 100%;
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
