<script setup lang="ts">
import { epochRange, stepRange } from '../flow/dataTimeline'
import { computed, ref } from 'vue'
import { ChevronRight, Plus, ListOrdered, X } from '@lucide/vue'
import { tx } from '../i18n/core'
import { doc, edit, focus, readonly, select } from '../flow/editor'
import { branchIndex } from '../flow/branches'
import { before, branchCatalog } from '../flow/graph'
import { effective } from '../flow/modules'
import {
  separateStageData,
  sharedStageData,
  addDataStage,
  dataStages,
  maxDataStages,
  modelDuration,
  scheduleFor,
  settingsText,
  sources,
} from '../flow/dataStages'
import {
  endEpoch,
  endStep,
  stageDefault,
  stageLimit,
  stageUnitTitle,
  unitChoices,
  type StageEnd,
} from '../flow/dataStageUnits'
import { switchStageUnit } from '../flow/fields'
import ModeButtons from './ModeButtons.vue'
import { resolutionKey, resolutionList } from '../flow/size'
import { datasetName } from '../library/datasetNames'
import { resolved } from '../flow/resources'
import type { Block } from '../flow/types'
import { notify, snapshot } from '../client'
import { errorMessage } from '../format'

const props = defineProps<{ host: Block }>()
const schedule = computed(() => scheduleFor(doc.value, props.host))
const rows = computed(() => dataStages(doc.value, schedule.value))
const last = computed(() => rows.value.at(-1))
const processor = computed(() =>
  schedule.value ? last.value?.processor : before(doc.value, props.host.id, 'data'),
)
const ready = computed(() => {
  const entries = sources(doc.value, processor.value)
  return entries.length && entries.every((n) => n.kind === 'subset')
})
const canAdd = computed(
  () =>
    snapshot.value.capabilities.features.includes('data_stages') &&
    ready.value &&
    props.host.kind !== 'data_stage' &&
    rows.value.length < maxDataStages &&
    !readonly.value,
)
const open = ref(false)
const end = ref(1000),
  total = ref(2000),
  side = ref(768),
  newSource = ref(false)
const error = ref('')
const createUnit = ref<StageEnd>(endStep)
const unit = computed(() => last.value?.unit ?? createUnit.value)
const byEpoch = computed(() => unit.value === endEpoch)
const maxEnd = computed(() => stageLimit(unit.value))
const epochSupport = computed(() => !!branchCatalog(doc.value, props.host, snapshot.value).fields[endEpoch])
const choices = computed(() => unitChoices(epochSupport.value))
const duration = computed(() =>
  props.host.kind === 'train' ? modelDuration(doc.value, props.host, unit.value) : 0,
)
const field = computed(() => branchCatalog(doc.value, props.host, snapshot.value).fields[resolutionKey])

function sourceName(processor?: Block) {
  const items = sources(doc.value, processor)
  const first = items[0]
  const path = first ? String(effective(doc.value, first)['data.directory'] ?? '') : ''
  const name =
    (path && datasetName(path, first?.dataset_id)) ||
    first?.label ||
    (path && resolved(path).split(/[/\\]/).filter(Boolean).at(-1)) ||
    tx('未选择目录')
  return items.length > 1 ? tx('{0} 等 {1} 个数据集', name, items.length) : name
}
function locate(id?: string) {
  if (!id) return
  select(id)
  focus.value = { id }
}
function visitSource(processor?: Block) {
  const entries = sources(doc.value, processor)
  locate(entries.length === 1 ? entries[0].id : processor?.id)
}
function split(stage: Block) {
  if (readonly.value) return
  try {
    const result = separateStageData(doc.value, stage)
    if (result && edit(result.change)) locate(result.selected)
  } catch (err) {
    notify(err)
  }
}
const durations = new Map<StageEnd, { end: number; total: number }>()
function setCreationUnit(next: StageEnd) {
  if (open.value) durations.set(unit.value, { end: end.value, total: total.value })
  createUnit.value = next
  error.value = ''
  const saved = durations.get(unit.value)
  const target = Number(
    effective(doc.value, props.host)[byEpoch.value ? 'training.max_epochs' : 'training.max_steps'],
  )
  const fallback = target >= 2 ? target : stageDefault(unit.value) * 2
  total.value = duration.value > 0 ? duration.value : (saved?.total ?? fallback)
  end.value = last.value
    ? Math.min(maxEnd.value, last.value.end + stageDefault(unit.value))
    : (saved?.end ?? Math.floor(total.value / 2))
}
function begin() {
  durations.clear()
  newSource.value = false
  const task = props.host
  const epochs =
    task.kind === 'train' &&
    (modelDuration(doc.value, task, endEpoch) > 0 ||
      (!modelDuration(doc.value, task) && Number(effective(doc.value, task)['training.max_epochs']) > 0))
  setCreationUnit(epochSupport.value && epochs ? endEpoch : endStep)
  const original = Number(settingsText(doc.value, processor.value))
  side.value = last.value
    ? original === 1024
      ? 1280
      : 1024
    : original > 0 && original <= 768
      ? Math.min(original, 512)
      : 768
  open.value = true
}
function add() {
  if (!canAdd.value) return
  error.value = ''
  try {
    resolutionList([side.value], field.value)
    const result = addDataStage(doc.value, props.host, {
      unit: unit.value,
      end: end.value,
      resolution: side.value,
      total: total.value,
      newSource: newSource.value,
    })
    if (!edit(result.change)) return
    open.value = false
    select(result.fresh?.id ?? result.schedule.id)
    focus.value = { fit: true }
  } catch (e) {
    error.value = errorMessage(e)
  }
}
</script>
<template>
  <section v-if="schedule || canAdd || host.kind === 'data_stage'" class="data-stages">
    <header v-if="schedule">
      <ListOrdered :size="15" />
      <strong>{{ tx('数据集排布') }}</strong>
      <span v-if="last">{{ byEpoch ? tx('共 {0} 轮', last.end) : tx('共 {0} 步', last.end) }}</span>
    </header>
    <ModeButtons
      v-if="schedule && last && host.kind !== 'data_stage' && !open && epochSupport"
      :title="stageUnitTitle()"
      :choices="choices"
      :active="unit"
      :disabled="readonly"
      @choose="switchStageUnit(schedule, $event)"
    />
    <div v-if="rows.length" class="stage-list">
      <div v-for="r in rows" :key="r.stage.id" :class="{ active: r.stage.id === host.id }">
        <button
          :class="{ bad: r.end < r.start || r.unit !== unit }"
          @click="locate(r.stage.id)"
          :title="r.unit === endEpoch ? tx('编辑结束轮次') : tx('编辑结束步数')"
        >
          {{
            r.end < r.start
              ? r.unit === endEpoch
                ? tx('结束轮次重复')
                : tx('结束步数重复')
              : r.unit === endEpoch
                ? epochRange(r.start, r.end)
                : stepRange(r.start, r.end)
          }}
          <ChevronRight :size="12" />
        </button>
        <button :disabled="!r.processor" @click="locate(r.processor?.id)" :title="tx('编辑分辨率与分桶')">
          {{ settingsText(doc, r.processor) }}
          <ChevronRight :size="12" />
        </button>
        <button
          class="source"
          :disabled="!r.processor"
          @click="visitSource(r.processor)"
          :title="sourceName(r.processor)"
        >
          <span>{{ sourceName(r.processor) }}</span>
          <ChevronRight :size="12" />
        </button>
        <div v-if="sharedStageData(doc, r.processor)" class="shared">
          <small>{{ tx('共用数据集') }}</small>
          <button
            v-if="!readonly && (branchIndex(doc).outgoing.get(r.stage.id)?.length ?? 0) === 1"
            class="outline"
            @click="split(r.stage)"
            :title="tx('为本阶段复制数据集，再单独更换目录。')"
          >
            {{ tx('单独设置') }}
          </button>
        </div>
      </div>
    </div>
    <small v-if="schedule">
      {{
        byEpoch
          ? tx('每轮遍历当前阶段的数据。预检会列出各段对应的步数。')
          : tx('按结束步数排序。切换数据时保留优化器和学习率进度。')
      }}
    </small>
    <small v-else-if="host.kind === 'data_stage'">
      {{ tx('左接数据集处理，右接数据集排布。起止位置均包含在内。') }}
    </small>
    <button v-if="canAdd && !open" class="outline create-arrangement" @click="begin">
      <Plus :size="15" />
      {{ schedule ? tx('追加数据集阶段') : tx('按步数或轮次切换分辨率或数据集') }}
    </button>
    <div v-if="open && canAdd" class="stage-form">
      <header>
        <strong>{{ schedule ? tx('追加数据集阶段') : tx('添加前置阶段') }}</strong>
        <button :aria-label="tx('关闭')" @click="open = false"><X :size="14" /></button>
      </header>
      <ModeButtons
        v-if="!schedule && epochSupport"
        :title="stageUnitTitle()"
        :choices="choices"
        :active="unit"
        @choose="setCreationUnit"
      />
      <small>{{ byEpoch ? tx('开始轮次') : tx('开始步数') }} · {{ (last?.end ?? 0) + 1 }}</small>
      <div class="stage-settings">
        <label>
          {{ byEpoch ? tx('结束轮次') : tx('结束步数') }}
          <input v-model.number="end" type="number" :min="(last?.end || 0) + 1" :max="maxEnd" />
        </label>
        <label>
          {{ tx('分辨率') }}
          <input v-model.number="side" type="number" min="64" max="2048" :step="field.multiple_of || 1" />
        </label>
      </div>
      <label class="new-source">
        <input v-model="newSource" type="checkbox" />
        {{ tx('新阶段另选数据集') }}
      </label>
      <template v-if="!schedule">
        <label>
          {{ byEpoch ? tx('全程总轮次') : tx('全程总步数') }}
          <input
            v-model.number="total"
            type="number"
            :min="end + 1"
            :max="maxEnd"
            :disabled="duration > 0"
          />
        </label>
        <small>
          {{
            byEpoch
              ? tx(
                  '第 {0} 轮起使用原数据及尺寸 {1}。排布接管训练总量，断开后恢复原设置。',
                  Number(end) + 1,
                  settingsText(doc, processor),
                )
              : tx(
                  '第 {0} 步起使用原数据及尺寸 {1}。排布接管训练总量，断开后恢复原设置。',
                  Number(end) + 1,
                  settingsText(doc, processor),
                )
          }}
        </small>
      </template>
      <small v-if="!newSource">{{ tx('复用现有数据集，各阶段可独立调整尺寸和分桶。') }}</small>
      <p v-if="duration < 0" role="alert">{{ tx('数据集排布和训练阶段需使用同一种单位。') }}</p>
      <p v-else-if="error" role="alert">{{ error }}</p>
      <button class="primary" @click="add" :disabled="duration < 0">{{ tx('生成并连接节点') }}</button>
    </div>
  </section>
</template>
<style scoped>
.data-stages,
.stage-form {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 9px;
}
.data-stages {
  margin-block: 10px;
}
header,
.new-source {
  display: flex;
  align-items: center;
  gap: 6px;
}
header > :last-child {
  margin-left: auto;
}
.stage-settings,
.stage-list > div {
  display: grid;
  grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr);
  gap: 6px;
}
.stage-form,
.stage-list {
  border: 1px solid var(--line);
  background: var(--panel);
  padding: 10px;
}
.stage-list {
  padding: 4px;
  max-height: 260px;
  overflow: auto;
}
.stage-list > div {
  gap: 0;
  padding: 3px;
}
.stage-list > div + div {
  border-top: 1px solid var(--line);
}
.stage-list button {
  font-size: 12px;
  min-width: 0;
  justify-content: space-between;
  text-align: left;
  padding: 5px;
  overflow-wrap: anywhere;
}
.stage-list button svg {
  flex: none;
}
.stage-list .source {
  grid-column: 1/-1;
  color: var(--muted);
}
.shared {
  grid-column: 1/-1;
  padding: 3px 5px;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 6px;
}
.shared button {
  padding: 3px 8px;
  min-height: 25px;
}
.source span {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
.stage-list .active {
  background: var(--active);
}
input[type='number'] {
  width: 100%;
  margin-top: 5px;
}
small {
  color: var(--muted);
  line-height: 1.6;
}
[role='alert'],
.bad {
  color: var(--error);
}
</style>
