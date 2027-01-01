<script setup lang="ts">
import { engineMessage } from '../i18n/engine.ts'
import { uiLocale, tx, messageMap } from '../i18n/core.ts'
import { watch, computed } from 'vue'
import {
  ListRestart,
  Plus,
  Play,
  Images,
  Square,
  RefreshCw,
  Box,
  ArrowRight,
  TriangleAlert,
} from '@lucide/vue'
import { display } from '../flow/labels'
import { activeCount } from './state'
import ParamSelect from '../ui/ParamSelect.vue'
import TrialGrid from './TrialGrid.vue'
import SamplingForm from './SamplingForm.vue'
import type { SamplingRun, SamplingSession } from './samplingSession'
import { useSamplingTask } from './useSamplingTask'
import SamplingReview from './SamplingReview.vue'
const props = defineProps<{ run?: SamplingRun; session: SamplingSession; localEnabled: boolean }>()
const emit = defineEmits<{
  lock: [value: boolean, running: boolean]
  back: []
  models: []
  local: []
  changeRun: []
}>()
const {
  single,
  draft,
  files,
  missing,
  unavailable,
  base,
  recent,
  saved,
  loading,
  pending,
  error,
  confirm,
  view,
  busy,
  locked,
  count,
  issue,
  retry,
  open,
  preview,
  start,
  cancel,
  reset,
} = useSamplingTask(props.session, props.run)
const phases: Record<string, string> = messageMap({
  starting: '核验任务',
  verifying: '核对本地底模',
  encoding: '编码提示词',
  loading: '加载模型',
  drawing: '正在生成',
  complete: '已生成',
  canceled: '已取消',
  failed: '生成中断',
  canceling: '正在取消',
})
// Only show a percentage for stages with measured work. Progress for a
// denoising pass is relative to the current image, not the model check.
const progress = computed(() => {
  const current = view.value
  if (current?.phase === 'verifying' && current.model_total && current.model_bytes != null)
    return Math.min(1, current.model_bytes / current.model_total)
  if (current?.phase === 'drawing' && current.iterations && current.iteration)
    return Math.min(1, current.iteration / current.iterations)
})
const available = computed(() => !props.run || files.value.length > 0 || (single.value && base.value))
const source = computed(() => view.value?.source ?? confirm.value?.quote.source)
const editing = computed(
  () => !loading.value && !view.value && !confirm.value && !!draft.value && available.value,
)
function reuse() {
  const parameters = view.value?.plan.sample ?? draft.value?.sample
  if (!parameters) return
  props.session.local.sample = JSON.parse(JSON.stringify(parameters))
  if (props.run && props.session.local.baseModel !== props.run.base_model) {
    props.session.local.model = undefined
    props.session.local.baseModel = undefined
    props.session.local.modelIssue = ''
  }
  emit('local')
}
watch([locked, busy], ([v, running]) => emit('lock', v, running), { immediate: true })
</script>

<template>
  <section class="sampling-task" :aria-label="tx('采样任务')" :aria-busy="loading || pending">
    <div v-if="run || recent.length || source" v-show="run || !editing" class="task-bar">
      <button
        v-if="run && localEnabled"
        class="outline return-local"
        :disabled="locked"
        @click="emit('local')"
      >
        <Box :size="15" />
        {{ tx('本地采样') }}
      </button>
      <button v-if="run" class="change-run" :disabled="locked" @click="emit('changeRun')">
        <ListRestart :size="16" />
        {{ tx('切换任务') }}
      </button>
      <div class="run-title" v-if="run">
        <strong :title="run.name">{{ run.name }}</strong>
        <span>{{ display(run.base_model) }} · {{ display(run.adapter) }} · {{ run.id.slice(0, 7) }}</span>
      </div>
      <div v-else class="run-title">
        <strong>{{ source?.name ?? tx('本地采样') }}</strong>
        <span v-if="source">
          {{ display(source.base_model) }}{{ source.group ? ' · ' + source.group : '' }}
        </span>
      </div>
      <span v-if="view" class="history-label">{{ tx('生成记录') }}</span>
      <Teleport to="#local-records" :disabled="!!run || !editing">
        <ParamSelect
          v-if="recent.length && !confirm"
          class="history"
          :aria-label="tx('生成记录')"
          :value="view?.id ?? ''"
          :disabled="locked"
          @change="open(($event.target as HTMLSelectElement).value)"
        >
          <option disabled value="">{{ tx('生成记录（{0}）', recent.length) }}</option>
          <option v-for="r in recent" :key="r.id" :value="r.id">
            {{ new Date(r.created * 1000).toLocaleString(uiLocale(), { hour12: false }) }}
          </option>
        </ParamSelect>
      </Teleport>
    </div>
    <div v-if="unavailable || missing.length" class="absent" role="status">
      <TriangleAlert :size="16" />
      <span>
        {{ unavailable || tx('有 {0} 份权重已丢失或大小改变，已从可选项中移除', missing.length) }}。{{
          recent.length ? tx('仍可查看已有样图。') : ''
        }}
      </span>
      <button v-if="localEnabled && (draft || view)" :disabled="locked" class="outline" @click="reuse">
        {{ tx('复用采样参数') }}
        <ArrowRight :size="14" />
      </button>
    </div>
    <div v-if="error" class="error sampling-error" role="alert">
      {{ error }}
      <button v-if="!loading && !view" class="outline" @click="retry" :disabled="pending">
        <RefreshCw :size="14" />
        {{ tx('重试') }}
      </button>
    </div>
    <div
      class="sampling-content"
      :class="{ 'viewing-samples': !!view, 'editing-sample': editing || !!confirm }"
      :key="view?.id || (confirm ? 'review' : 'form')"
    >
      <template v-if="view">
        <p v-if="view.error || view.warning" class="error">
          {{ engineMessage(view.error || view.warning || '') }}
        </p>
        <TrialGrid
          :key="view.id"
          :view="view"
          :files="files"
          :directory="run?.directory ?? ''"
          :missing="missing"
          :single="single"
          @favorites="view = { ...view, favorites: $event }"
        />
      </template>
      <p v-else-if="loading" role="status">{{ tx('正在读取采样参数…') }}</p>
      <SamplingReview v-else-if="confirm" v-bind="confirm" :files="files" :single="single" />
      <div v-else-if="unavailable" class="lost-output">
        <Box :size="26" />
        <strong>{{ tx('训练输出不可用') }}</strong>
        <p>{{ tx('请在本地采样中选择底模，可重新指定已移动的 LoRA 或 LoKr。') }}</p>
        <button class="primary" v-if="localEnabled" @click="emit('local')">{{ tx('选择本地模型') }}</button>
      </div>
      <p v-else-if="!error && !available">
        {{
          tx(
            '此任务没有可用的已核验权重。{0}',
            base ? tx('可以切换到「单图采样」仅使用底模。') : tx('请切换到已导出权重的训练任务。'),
          )
        }}
      </p>
      <SamplingForm
        v-if="!loading && !view && !confirm && draft && available"
        :draft="draft"
        :files="files"
        :saved="saved"
        :single="single"
        :base="base"
        :local="run ? undefined : session.local"
        :inert="pending"
        @models="emit('models')"
      />
    </div>
    <footer v-if="!loading && (view || confirm || (available && draft))" class="sample-actions">
      <template v-if="view">
        <div class="phase-line" v-if="progress != null" aria-hidden="true">
          <i :style="{ transform: 'scaleX(' + progress + ')' }" />
        </div>
        <span class="phase" role="status">
          {{ phases[view.phase] }}
          <template v-if="view.phase === 'verifying' && progress != null">
            {{ Math.floor(100 * progress) }}%
          </template>
          {{ tx('· {0} / {1} 张', view.images.length, view.count) }}
          <span v-if="view.phase === 'drawing' && view.iteration">
            {{ tx('· {0} / {1} 步', view.iteration, view.iterations) }}
          </span>
        </span>
        <template v-if="busy">
          <small>{{ tx('离开页面后继续生成，退出服务会取消') }}</small>
          <button class="outline" @click="emit('back')">{{ tx('后台继续') }}</button>
          <button class="danger" :disabled="pending || view.phase === 'canceling'" @click="cancel">
            <Square :size="14" />
            {{ tx('取消生成') }}
          </button>
        </template>
        <button v-else-if="available && draft" class="primary" :disabled="pending" @click="reset">
          <Plus :size="15" />
          {{ single ? tx('继续采样') : tx('新建对比') }}
        </button>
      </template>
      <template v-else-if="confirm">
        <span v-if="activeCount" class="warning">{{ tx('请等训练队列空闲后再生成。') }}</span>
        <button class="outline" :disabled="pending" @click="reset">{{ tx('返回修改') }}</button>
        <button class="primary" :disabled="pending || !!activeCount" @click="start">
          <Play :size="15" />
          {{ tx('确认生成 {0} 张', confirm.quote.count) }}
        </button>
      </template>
      <template v-else-if="draft">
        <button
          v-if="run && localEnabled && !missing.length"
          class="outline reuse"
          @click="reuse"
          :disabled="locked"
        >
          {{ tx('复用采样参数') }}
        </button>
        <span v-if="activeCount || issue" class="warning" role="status">
          {{ activeCount ? tx('请等训练队列空闲后再生成。') : issue }}
        </span>
        <span v-else class="phase">
          {{ tx('预计 {0} 张 · 约 {1} 步去噪', count, count * draft.sample.steps) }}
        </span>
        <button class="primary" :disabled="!!issue || pending || !!activeCount" @click="preview">
          <Images :size="16" />
          {{ tx('核对出图数量') }}
        </button>
      </template>
    </footer>
  </section>
</template>
<style scoped>
.sampling-task {
  --gutter: var(--gutter-page);
  display: flex;
  flex-direction: column;
  min-height: 0;
  flex: 1;
}
.task-bar,
.sample-actions {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 16px var(--gutter);
  background: var(--panel);
  flex: none;
  font-size: 13px;
}
.task-bar {
  border-bottom: 1px solid var(--line);
}
.change-run {
  color: var(--a);
  border: 1px solid var(--line);
  background: var(--surface);
  padding-inline: 10px;
}
.run-title {
  min-width: 0;
  flex: 1;
  display: flex;
  align-items: baseline;
  gap: 12px;
}
.run-title strong,
.run-title span {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  min-width: 0;
}
.run-title strong {
  font-size: 14px;
}
.run-title span {
  color: var(--muted);
  flex: none;
  max-width: 65%;
  font-size: 12px;
}
.history-label {
  color: var(--muted);
}
.history {
  max-width: 38%;
  width: auto;
  color: var(--a);
}
.sampling-content {
  flex: 1;
  overflow: auto;
  min-height: 0;
  padding: 16px var(--gutter) 24px;
  overscroll-behavior: contain;
}
.sampling-content.editing-sample {
  padding: 0;
}
.sampling-task > .sampling-error,
.absent {
  padding: 9px var(--gutter);
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 13px;
  background: var(--warn-bg);
  margin: 0;
  max-height: 25%;
  overflow: auto;
  flex: none;
}
.absent {
  color: var(--warn);
}
.absent span,
.sampling-error span {
  overflow-wrap: anywhere;
}
.absent button,
.sampling-error button {
  flex: none;
  font-size: 12px;
  min-height: 26px;
  padding: 4px 8px;
  margin-left: auto;
}
.lost-output {
  display: grid;
  justify-items: center;
  text-align: center;
  gap: 10px;
  padding: 32px 0;
}
.lost-output svg {
  color: var(--a);
}
.task-bar button,
.task-bar select,
.reuse {
  font-size: 13px;
  min-height: 31px;
}
.task-bar {
  padding-block: 8px;
  gap: 8px;
}
@container (max-width:640px) {
  .task-bar {
    flex-wrap: wrap;
  }
  .task-bar .run-title {
    order: -1;
    flex-basis: 100%;
    flex-direction: row;
    display: flex;
  }
  .task-bar .history {
    margin-left: auto;
    max-width: 100%;
  }
  .absent,
  .sampling-task > .sampling-error {
    flex-wrap: wrap;
    gap: 5px;
  }
  .return-local svg,
  .change-run svg {
    display: none;
  }
}
.viewing-samples {
  container-type: size;
}
.error {
  overflow-wrap: anywhere;
  margin-bottom: 12px;
}
.phase-line {
  position: absolute;
  left: 0;
  right: 0;
  top: -1px;
  height: 4px;
  overflow: hidden;
  background: var(--line);
}
.phase-line i {
  display: block;
  width: 100%;
  height: 100%;
  background: var(--a);
  transform-origin: left;
}
@media (prefers-reduced-motion: no-preference) {
  .phase-line i {
    transition: transform 250ms ease-out;
  }
}
.sample-actions {
  position: relative;
  border-top: 1px solid var(--line);
  justify-content: flex-end;
  flex-wrap: wrap;
}
.phase,
.warning {
  color: var(--a);
  font-weight: 600;
  margin-right: auto;
  overflow-wrap: anywhere;
}
.warning {
  color: var(--muted);
}
small {
  color: var(--muted);
  font-size: 12px;
}
@container (max-width:780px) {
  .run-title {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 2px;
  }
  .run-title span {
    max-width: 100%;
  }
  .history-label,
  .sample-actions small {
    display: none;
  }
}
@container (max-width:540px) {
  .task-bar,
  .sample-actions {
    padding: 8px 10px;
    gap: 6px;
  }
  .task-bar {
    flex-wrap: wrap;
  }
  .run-title {
    order: -1;
    flex: 1 1 100%;
    display: flex;
    gap: 8px;
  }
  .run-title span {
    max-width: 72%;
  }
  .history {
    max-width: calc(100% - 100px);
    margin-left: auto;
    font-size: 12px;
  }
  .sample-actions button {
    font-size: 12px;
    padding: 7px 9px;
  }
  .sample-actions {
    font-size: 12px;
  }
  .sampling-content {
    padding: 10px;
  }
}
</style>
