<script setup lang="ts">
import { engineMessage } from '../i18n/engine.ts'
import { tx, messageMap } from '../i18n/core.ts'
import { computed, defineAsyncComponent, ref, useId, watch } from 'vue'
import { effectiveParameters, filterParameters } from '../flow/effectiveParameters'
import { lost, paused } from '../run/state'
import { busy, canSubmit, issue, pending } from '../run/submission'
import { usePreflightSubmit } from './usePreflightSubmit'
import { attention, focusSetting, prepareOpen } from './setup'
import CheckOverview from './CheckOverview.vue'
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
import CheckProgress from './CheckProgress.vue'
import Modal from './Modal.vue'
import { check as info, checkIntent, dismiss, checkedFlow, engineReview } from '../flow/preflight'
import { returnToEditor, saveText } from '../flow/editor'
import { bytes } from '../format'
import { label, display } from '../flow/labels'
import { specs } from '../client'
const ProjectionFix = defineAsyncComponent(() => import('./ProjectionFix.vue'))
const BatchAdvice = defineAsyncComponent(() => import('./BatchAdvice.vue'))
const noticeId = useId()
const { approved, expired, notice, submit, repeat } = usePreflightSubmit()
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
        tx('训练 {0}', tasks.findIndex((n) => n.id === w?.target) + 1)
    : ''
})
const checkingToRun = computed(() => checkIntent.value === 'run' && info.value?.state === 'checking')
const heading = computed(() =>
  checkingToRun.value
    ? tx('预检并运行')
    : info.value?.scope === 'statistics'
      ? tx('数据集统计')
      : info.value?.scope === 'plan_preview'
        ? tx('训练计划预览')
        : info.value?.scope === 'preview'
          ? tx('预处理预览')
          : info.value?.scope === 'model'
            ? tx('模型检查')
            : info.value?.scope === 'dataset'
              ? tx('数据集检查')
              : tx('训练预检'),
)
const stateText = messageMap({
  checking: '正在读取本地文件',
  ready: '检查通过',
  failed: '需要调整',
  blocked: '无法继续',
  download: '需要补齐模型',
})
const tab = ref('概览'),
  filter = ref('')
watch(
  () => info.value?.state,
  (state) => {
    if (state !== 'checking') return
    tab.value = '概览'
    filter.value = ''
  },
)
function showParameters(defaultsOnly: boolean) {
  tab.value = '生效参数'
  filter.value = defaultsOnly ? tx('引擎默认') : ''
}
watch(
  () => engineReview.value?.reviewDefaults,
  (review) => {
    if (review && info.value?.native) showParameters(true)
  },
  { immediate: true },
)
const allFields = computed(() => effectiveParameters(info.value, checkedFlow.value, specs.value))
const fields = computed(() => filterParameters(allFields.value, filter.value))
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
    <details v-if="info.resume_changes?.length" :open="!!info.error" class="resume-changes summary-strip">
      <summary>{{ tx('与续训来源相比 · {0} 项设置变化', info.resume_changes.length) }}</summary>
      <p v-for="field in info.resume_changes" :key="field.key">
        <span :title="field.key">{{ label(field.key) }}</span>
        <b v-if="field.before != null">{{ display(field.before) }} → {{ display(field.after) }}</b>
        <span v-else>{{ tx('已更改') }}</span>
      </p>
      <small>{{ tx('列出来源任务与当前配置的差异，能否恢复以完整预检为准。') }}</small>
    </details>
    <template v-if="info.state === 'checking'">
      <p v-if="checkingToRun" class="run-hint">
        {{ tx('检查通过后自动加入训练队列。关闭预检弹窗可取消本次运行。') }}
      </p>
      <CheckProgress :progress="info.progress" />
    </template>
    <template v-else-if="info.error">
      <p class="error">{{ engineMessage(info.error.message) }}</p>
      <ProjectionFix
        v-if="info.scope === 'train' && info.error.code === 'projection_conflict' && info.error.adjustment"
        :adjustment="info.error.adjustment"
      />
      <p v-if="info.guidance" class="recovery-tip summary-strip">
        <strong>{{ engineMessage(info.guidance.title) }}</strong>
        {{ engineMessage(info.guidance.help) }}
      </p>
      <button v-if="info.error.node" class="outline" @click="locate(info.error.node, info.error.field)">
        {{ tx('定位{0}', info.error.field ? label(info.error.field) : tx('节点')) }}
        <ArrowUpRight :size="15" />
      </button>
      <div v-if="otherIssues.length" class="other-issues">
        <h4>{{ tx('当前分支还需核对') }}</h4>
        <button
          v-for="({ row, issue: item }, i) in otherIssues"
          :key="i"
          @click="locate(row.node.id, item.field)"
        >
          <span>{{ row.title }} · {{ engineMessage(item.message) }}</span>
          <ArrowUpRight :size="14" />
        </button>
      </div>
      <button v-if="info.scope === 'train'" class="prepare-all" @click="prepare">
        {{ tx('打开训练准备') }}
      </button>
    </template>
    <template v-else>
      <p v-if="which && info.scope === 'train'">
        {{ tx('本次只执行　') }}
        <strong>{{ which }}</strong>
      </p>
      <EngineVersionReview
        v-if="engineReview"
        :key="info.id"
        :expired="expired"
        :multiple="!!which"
        :filtered="info.native ? tab === '生效参数' && filter === tx('引擎默认') : undefined"
        @parameters="showParameters"
      />
      <p v-if="info.initial" class="starting-mode">
        <template v-if="info.initial.mode === 'weights'">
          {{ tx('{0}权重初始化 · 从第 0 步开始，重新创建优化器', info.initial.origin?.ema ? 'EMA ' : '') }}
        </template>
        <template v-else-if="info.start_step != null">
          {{
            tx(
              '完整续训 · 已完成 {0} 步，下一步 {1}，总目标 {2} 步',
              info.start_step,
              info.start_step + 1,
              info.plan?.total_steps,
            )
          }}
        </template>
        <template v-else>{{ tx('完整续训 · 补齐模型后再核验恢复进度') }}</template>
      </p>
      <div v-if="info.native" class="tabs">
        <button
          v-for="t in ['概览', '生效参数', '原生 TOML']"
          :key="t"
          :class="{ selected: tab === t }"
          @click="tab = t"
        >
          {{ tx(t) }}
        </button>
      </div>
      <BatchAdvice
        v-if="
          tab === '概览' &&
          !expired &&
          info.batch_offer &&
          checkIntent === 'inspect' &&
          info.state === 'ready'
        "
        :offer="info.batch_offer"
      />
      <CheckOverview v-if="tab === '概览'" :info="info" :flow="checkedFlow" @locate="locate" />
      <div v-else-if="tab === '生效参数'">
        <input
          v-model="filter"
          :aria-label="tx('筛选生效参数')"
          :placeholder="tx('筛选参数、原生字段或来源')"
        />
        <p>{{ tx('引擎解析后的值与来源。概览按当前数据集和批次换算训练进度。') }}</p>
        <div v-for="f in fields" :key="f.key" class="source-row">
          <span>
            {{ f.title }}
            <small>{{ f.key }}</small>
          </span>
          <span>{{ f.text || '—' }}</span>
          <button :disabled="['default', 'service'].includes(f.src)" @click="locate(f.src, f.field)">
            {{ f.name }}
          </button>
        </div>
      </div>
      <div v-else>
        <p>{{ tx('含本机绝对路径与提示词。导出前请确认分享范围。') }}</p>
        <pre>{{ info.native }}</pre>
      </div>
    </template>
    <label
      class="authorize"
      v-if="!expired && info.scope === 'train' && info.state === 'download' && info.models"
    >
      <input type="checkbox" :disabled="busy" v-model="approved" />
      {{
        tx(
          '我允许本次从 Hugging Face 下载上面列出的 {0} 个缺件（共 {1}）。清单扩大时重新确认。',
          info.models.missing.length,
          bytes(info.models.download_bytes),
        )
      }}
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
        {{ tx('导出 TOML') }}
      </button>
      <div class="grow" />
      <button class="outline" :disabled="busy" @click="dismiss">
        {{ checkingToRun ? tx('取消运行') : info.state === 'checking' ? tx('取消检查') : returnToEditor }}
      </button>
      <p v-if="!canSubmit && info.scope === 'train'" class="warning">
        {{ tx('服务缺少训练控制能力，请检查版本。') }}
      </p>
      <button v-if="expired && canSubmit" class="primary" :disabled="busy || !!pending" @click="repeat">
        {{ tx('重新预检') }}
      </button>
      <button
        v-else-if="canSubmit && info.scope === 'train' && info.state === 'download'"
        class="primary"
        :disabled="!approved || busy || !!pending"
        :aria-describedby="notice ? noticeId : undefined"
        @click="submit"
      >
        <CloudDownload :size="16" />
        {{ busy ? tx('正在提交') : tx('排队补齐并训练') }}
      </button>
      <button
        v-else-if="canSubmit && info.scope === 'train' && info.state === 'ready'"
        class="primary"
        :disabled="busy || !!pending"
        :aria-describedby="notice ? noticeId : undefined"
        @click="submit"
      >
        <ListPlus :size="16" />
        {{ busy ? tx('正在提交') : tx('排队运行{0}', which ? ' ' + which : '') }}
      </button>
    </template>
  </Modal>
</template>
<style scoped src="../styles/checkContent.css"></style>
<style scoped>
.resume-changes {
  max-height: 210px;
  overflow: auto;
  font-size: 13px;
  padding: 8px 12px;
  margin-bottom: 10px;
}
.resume-changes summary {
  cursor: pointer;
  color: var(--a);
  font-weight: 600;
}
.resume-changes p {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin: 6px 0;
  font-variant-numeric: tabular-nums;
}
.resume-changes small {
  color: var(--muted);
}
.recovery-tip {
  padding: 10px 12px;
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
.check-tag.download {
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
.source-row {
  display: grid;
  align-items: center;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(90px, auto);
  font-size: 13px;
  padding: 8px 0;
  border-bottom: 1px solid var(--line);
  overflow-wrap: anywhere;
  gap: 12px;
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
  .source-row {
    grid-template-columns: 1fr;
  }
}
</style>
