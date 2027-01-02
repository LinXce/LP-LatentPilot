<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import { dataStages, settingsText, stageBoundary } from '../flow/dataStages'
import { endEpoch } from '../flow/dataStageUnits'
import { epochRange, stepRange } from '../flow/dataTimeline'
import DataStageStart from './DataStageStart.vue'
import { datasetName } from '../library/datasetNames'
import { cardSettings, detailRows } from '../flow/cardProperties'
import { cardTransition } from './useCardPresentation'
import { parameterSlot } from '../flow/parameterRows'
import {
  cardHeight,
  cardScale,
  cardWidth,
  defaultCardWidth,
  minCardWidth,
  maxCardWidth,
  maxCardPercent,
  minCardPercent,
  naturalHeight,
  shownRows,
  detailHeight,
  detailRowLimit,
  detailRowPitch,
  type StageBlock,
} from '../flow/dimensions'
import { focusSetting } from './setup'
import { hints } from '../flow/hints'
import { computed, useId } from 'vue'
import Observation from '../run/Observation.vue'
import { isObserver } from '../run/observers'
import { comparisonNode } from '../run/state'
import { branchIndex } from '../flow/branches'
import InlineField from './InlineField.vue'
import StrategyPicker from './StrategyPicker.vue'
import ResizeGrip from './ResizeGrip.vue'
import {
  ChevronDown,
  Settings2,
  ChevronsRight,
  ChevronUp,
  UnfoldHorizontal,
  FoldHorizontal,
  ScanEye,
} from '@lucide/vue'
import { specs, online } from '../client'
import type { ValueInput } from '../flow/valuePorts'
import { effective, parts } from '../flow/modules'
import DatasetPreviewButton from '../library/DatasetPreviewButton.vue'
import { toggleParts } from '../flow/moduleActions'
import { canPreview, preflight, previewFor, reopenPreview } from '../flow/preflight'
import { doc, patch, jump, readonly, edit, select } from '../flow/editor'
import { color, icons, localSocketY } from '../flow/visual'
import { quick } from '../flow/labels'
import { fieldsFor } from '../flow/fields'
const emit = defineEmits<{
  editSettings: [id: string, key?: string]
  toggleDetails: [id: string]
  toggleFold: [id: string]
  previewSize: [id: string, size?: Pick<StageBlock, 'card_scale' | 'card_width'>]
  previewRows: [id: string, rows?: number]
  resizeRows: [id: string, rows: number, revealAll?: boolean]
}>()
const props = defineProps<{
  n: StageBlock
  chosen: boolean
  active: boolean
  compact: boolean
  resizable?: boolean
  animate?: boolean
  wireTypes?: { side: string; types: string[] }
  sharedInput?: ValueInput
}>()
const n = computed(() => props.n)
const spec = computed(() => specs.value[n.value.kind])
const title = computed(() => n.value.label || spec.value?.title || n.value.kind)
// In overview mode there are no field rows. Keep adjacent branches distinguishable.
const heading = computed(() => {
  const block = n.value
  if (block.label || !(props.compact || block.folded)) return title.value
  if (block.kind === 'subset') {
    const path = effective(doc.value, block)['data.directory']
    if (typeof path === 'string') return datasetName(path, block.dataset_id) || title.value
  }
  if (block.kind === 'dataset') return title.value + ' · ' + settingsText(doc.value, block)
  if (block.kind === 'data_stage') {
    const range = stageBoundary(doc.value, block).current
    if (range)
      return range.unit === endEpoch
        ? epochRange(range.start, range.end)
        : stepRange(range.start, range.end)
  }
  return title.value
})
const windows = computed(() => (n.value.kind === 'data_schedule' ? dataStages(doc.value, n.value) : []))
const training = computed(() => n.value.kind === 'train')
const preview = computed(() => (n.value.kind === 'preview' ? previewFor(n.value.id) : undefined))
const modules = computed(() => parts(doc.value, n.value, specs.value))
const expanded = computed(() => modules.value.every((p) => p.source))
const connected = computed(() => new Set(modules.value.filter((p) => p.source).map((p) => p.kind)))
const warnings = computed(() => hints(doc.value, n.value, spec.value, fieldsFor(n.value)))
const fields = computed(() => cardSettings(n.value))
const rows = computed(() => fields.value.common)
const full = computed(() => !!n.value[detailHeight])
const details = computed(() => (full.value ? detailRows(n.value, fields.value.extra) : []))
const detailId = useId()
const scrollable = computed(() => details.value.length > shownRows(n.value))
function showAllRows() {
  const count = fields.value.extra.length
  const fit = shownRows(n.value) !== count
  emit('resizeRows', n.value.id, fit ? count : count > detailRowLimit ? detailRowLimit : 0, true)
}
const toggleTitle = computed(() =>
  tx(
    '{0}「{1}」的详细设置，共 {2} 项{3}{4}',
    full.value ? tx('收起') : tx('展开'),
    title.value,
    fields.value.extra.length,
    fields.value.changed ? tx('，已修改 {0} 项', fields.value.changed) : '',
    (full.value ? scrollable.value : fields.value.extra.length > detailRowLimit)
      ? tx('。可在节点内滚动查看')
      : '',
  ),
)
const editable = computed(
  () =>
    !!spec.value &&
    spec.value.version === n.value.version &&
    (!!quick[n.value.kind] || n.value.kind === 'value'),
)
// Native scrolling owns the wheel, including at the two ends of the list.
// Keep a focused number input from changing the training value on scroll.
function scrollDetails(e: WheelEvent) {
  if (e.ctrlKey || e.metaKey) return
  e.stopPropagation()
  if (!(
    e.target instanceof HTMLInputElement &&
    e.target.type === 'number' &&
    e.target === document.activeElement
  ))
    return
  e.preventDefault()
  const list = e.currentTarget as HTMLElement
  const unit = e.deltaMode === 1 ? detailRowPitch : e.deltaMode === 2 ? list.clientHeight : 1
  list.scrollTop += e.deltaY * unit
}
function chooseTarget() {
  edit({ target: n.value.id })
  jump(n.value.id)
}
function sizeTo(key: 'card_width' | 'card_scale', value: number) {
  const original = branchIndex(doc.value).byId.get(n.value.id)
  if (readonly.value || !original) return
  const fallback = key === 'card_scale' ? 1 : defaultCardWidth(original)
  if ((original[key] ?? fallback) === value) return
  select(original.id)
  patch(original.id, { [key]: value === fallback ? undefined : value })
}
</script>
<template>
  <article
    :data-node="n.id"
    :title="compact ? tx('双击放大节点查看和编辑参数') : undefined"
    :class="['block', n.kind, { chosen, active, compact, folded: n.folded }]"
    :style="{
      '--tint': color(n.kind),
      '--inverse-card': 1 / cardScale(n),
      width: cardWidth(n) + 'px',
      height: naturalHeight(n) + 'px',
      '--card-height': cardHeight(n) + 'px',
      '--detail-height': full ? naturalHeight(n) - cardHeight(n) + 'px' : undefined,
      '--summary-shift': (naturalHeight(n) - 48) / 2 + 'px',
      transform: 'translate(' + n.x + 'px,' + n.y + 'px) scale(' + cardScale(n) + ')',
    }"
    tabindex="0"
    @keydown.enter.self="jump(n.id)"
    @dblclick.self.stop="jump(n.id)"
  >
    <header>
      <component :is="icons[n.kind] || icons.unknown" :size="19" />
      <strong :title="compact && heading === title && !n.label ? undefined : heading">{{ heading }}</strong>
      <DatasetPreviewButton
        v-if="!compact && editable && n.kind === 'subset'"
        icon-only
        :params="effective(doc, n, specs)"
      />
      <button
        v-if="!compact && editable"
        class="more-settings"
        :title="tx('编辑「{0}」的全部参数', title)"
        :aria-label="tx('{0} · 全部参数', title)"
        @click="emit('editSettings', n.id)"
      >
        <Settings2 :size="15" />
      </button>
      <button
        v-if="modules.length && n.kind !== 'sample' && !compact && !readonly"
        class="split"
        :title="expanded ? tx('合并组件') : tx('拆分组件')"
        :aria-label="expanded ? tx('合并组件') : tx('拆分组件')"
        @click="toggleParts(n, expanded)"
      >
        <component :is="expanded ? FoldHorizontal : UnfoldHorizontal" :size="15" />
      </button>
      <button
        v-if="warnings.length"
        class="count"
        :title="warnings.map((h) => h.message).join('，')"
        :aria-label="warnings[0].message"
        @click="focusSetting(n.id, warnings[0].field)"
      >
        {{ warnings.length }}
      </button>
      <button
        v-if="!compact"
        :aria-label="tx('折叠或展开节点')"
        :disabled="readonly"
        @click="emit('toggleFold', n.id)"
      >
        <component :is="n.folded ? ChevronDown : ChevronUp" :size="15" />
      </button>
    </header>
    <template v-for="side in ['in', 'out'] as const" :key="side">
      <template v-for="(s, i) in side === 'in' ? spec?.inputs : spec?.outputs" :key="s.id">
        <button
          v-if="side !== 'in' || s.id !== 'value' || sharedInput"
          :class="[
            'pin',
            side,
            {
              part: (s.module && s.id !== 'prompts') || (s.id === 'value' && side === 'in'),
              plugged: s.id === 'value' ? sharedInput?.connected : connected.has(s.id),
              suggested:
                side === 'in' && s.id === 'value'
                  ? sharedInput?.suggested
                  : wireTypes?.side === side && s.types.some((t) => wireTypes?.types.includes(t)),
            },
          ]"
          :title="
            training && side === 'out' && s.id === 'output'
              ? tx('保存 · 设置写入位置、间隔和导出精度')
              : training && side === 'out' && s.id === 'artifacts'
                ? tx('产物 · 查看续训检查点与权重路径')
                : s.label + (side === 'in' ? tx(' 输入') : tx(' 输出'))
          "
          :style="{ top: localSocketY(n, side, i, s.id) - 1 + 'px', '--wire': color(s.id) }"
          :aria-label="title + ' ' + s.label + (side === 'in' ? tx(' 输入') : tx(' 输出'))"
          :data-pin="s.id"
          :data-owner="n.id"
          :data-side="side"
        >
          <span v-if="(!compact || animate) && !n.folded && (s.id !== 'value' || side !== 'in')">
            {{ s.label }}
            <b v-if="s.required && (side === 'in' || (training && s.id === 'output'))">*</b>
          </span>
        </button>
      </template>
    </template>
    <Transition :css="false" v-bind="animate ? cardTransition : undefined">
      <div
        v-if="!n.folded && !compact"
        class="card-detail"
        :class="{ 'has-details': editable && fields.extra.length }"
      >
        <div v-if="rows.length" :class="training ? 'train-meta' : 'properties'">
          <StrategyPicker v-if="n.kind === 'runtime'" :node="n" compact />
          <DataStageStart v-if="n.kind === 'data_stage'" :node="n" compact />
          <InlineField
            v-for="r in rows"
            :key="r.owner.id + '-' + (r.interval?.steps ?? parameterSlot(r.key))"
            :host="n"
            :node="r.owner"
            :name="r.key"
            :field="r.field"
            :interval="r.interval"
            :value="r.value"
            :placeholder="r.placeholder"
            :hint="r.hint"
            :summary="r.summary"
            @open="emit('editSettings', r.owner.id, r.key)"
          />
        </div>
        <div v-else-if="n.kind === 'data_schedule'" class="properties">
          <span class="prop">
            {{
              windows.length
                ? windows[0].unit === endEpoch
                  ? tx('{0} 个阶段 · 共 {1} 轮', windows.length, windows.at(-1)!.end)
                  : tx('{0} 个阶段 · 共 {1} 步', windows.length, windows.at(-1)!.end)
                : tx('连接数据集阶段')
            }}
          </span>
          <button class="prop" @click="select(n.id)">
            {{ tx('查看排布') }}
            <ChevronsRight :size="15" />
          </button>
        </div>
        <div v-else-if="n.kind === 'comparison'" class="properties">
          <span class="prop">
            {{ tx('{0} 个分支 · 指标与提交参数', branchIndex(doc).incoming.get(n.id)?.length ?? 0) }}
          </span>
          <button class="prop" @click="comparisonNode = n.id">
            {{ tx('对比运行记录') }}
            <ChevronsRight :size="15" />
          </button>
        </div>
        <div v-else-if="['statistics', 'plan_preview'].includes(n.kind)" class="properties">
          <div class="sample-placeholder">
            <ScanEye :size="20" />
            <span>
              {{ n.kind === 'statistics' ? tx('分辨率 · 重复图 · Token') : tx('微批 · 更新次数 · 用时') }}
            </span>
          </div>
          <button
            class="outline"
            :disabled="!online || readonly || !!warnings.length"
            @click="preflight(n.kind, n.id)"
          >
            {{ n.kind === 'statistics' ? tx('统计数据集') : tx('预览训练计划') }}
          </button>
        </div>
        <div v-else-if="n.kind === 'preview'" class="properties">
          <button
            v-if="preview?.examples?.length"
            class="sample-strip"
            :title="tx('查看上次预览')"
            @click="reopenPreview(n.id)"
          >
            <img
              v-for="(item, i) in preview.examples.slice(
                0,
                preview.dataset?.slider_mode === 'paired' ? 2 : 3,
              )"
              :key="i"
              :alt="item.name"
              :src="'data:image/jpeg;base64,' + item.jpeg"
            />
          </button>
          <div v-else class="sample-placeholder">
            <ScanEye :size="24" />
            <span>
              {{ warnings.length ? tx('请先连接「数据集处理」') : tx('检查裁剪、翻转与文本标签') }}
            </span>
          </div>
          <button
            class="outline"
            :disabled="!canPreview || readonly || !!warnings.length"
            @click="preflight('preview', n.id)"
          >
            {{ preview ? tx('刷新预览') : tx('预览处理结果') }}
          </button>
        </div>
        <Observation v-else-if="isObserver(n)" :node="n" />
        <div v-else-if="!editable" class="observe">
          {{ spec && n.version === spec.version ? tx('等待运行数据') : tx('未知节点或版本') }}
        </div>
        <button
          v-if="editable && fields.extra.length"
          type="button"
          class="details-toggle nodrag"
          :aria-label="toggleTitle"
          :title="toggleTitle"
          :aria-expanded="full"
          :aria-controls="full ? detailId : undefined"
          @click="emit('toggleDetails', n.id)"
        >
          <component :is="full ? ChevronUp : ChevronDown" :size="14" />
          <span>{{ tx('{0}详细设置', full ? tx('收起') : tx('展开')) }}</span>
          <span class="extra-count">{{ tx('· {0} 项', fields.extra.length) }}</span>
          <small v-if="fields.changed">{{ tx('已改 {0}', fields.changed) }}</small>
        </button>
        <div
          v-if="full && details.length"
          :id="detailId"
          class="inline-extras nodrag"
          :class="{ scrollable }"
          :tabindex="scrollable ? 0 : undefined"
          role="region"
          :aria-label="tx('{0}的详细设置', title)"
          @wheel="scrollDetails"
          @keydown.space.self.stop
          @keydown.delete.stop
          @dblclick.stop
        >
          <InlineField
            v-for="r in details"
            :key="r.interval?.steps ?? parameterSlot(r.key)"
            :host="n"
            :node="r.owner"
            :name="r.key"
            :field="r.field"
            :interval="r.interval"
            :value="r.value"
            :placeholder="r.placeholder"
            :hint="r.hint"
            :summary="r.summary"
            @open="emit('editSettings', r.owner.id, r.key)"
          />
        </div>
        <button v-if="training" class="target" :disabled="readonly" @click="chooseTarget">
          <i :class="{ lit: doc.target === n.id }"></i>
          {{ doc.target === n.id ? tx('当前训练目标') : tx('设为训练目标') }}
          <ChevronsRight :size="15" />
        </button>
      </div>
    </Transition>
    <ResizeGrip
      v-if="resizable && !readonly && !compact && !n.folded && editable && fields.extra.length"
      side="bottom"
      :label="tx('调整「{0}」详细设置行数', title)"
      :pitch="detailRowPitch"
      :min="0"
      :max="fields.extra.length"
      :value="shownRows(n)"
      @preview="emit('previewRows', n.id, $event)"
      @change="emit('resizeRows', n.id, $event)"
      @reset="showAllRows"
    />
    <ResizeGrip
      v-if="resizable && !readonly && !compact && !n.folded"
      side="edge"
      :label="tx('调整「{0}」节点宽度', title)"
      :min="minCardWidth(n)"
      :max="maxCardWidth"
      :value="cardWidth(n)"
      @preview="emit('previewSize', n.id, $event === undefined ? undefined : { card_width: $event })"
      @change="sizeTo('card_width', $event)"
      @reset="sizeTo('card_width', defaultCardWidth(n))"
    />
    <ResizeGrip
      v-if="resizable && !n.folded && !readonly"
      side="corner"
      :label="tx('缩放「{0}」节点', title)"
      :min="minCardPercent"
      :max="maxCardPercent"
      :value="Math.round(cardScale(n) * 100)"
      @preview="emit('previewSize', n.id, $event === undefined ? undefined : { card_scale: $event / 100 })"
      @change="sizeTo('card_scale', $event / 100)"
      @reset="sizeTo('card_scale', 1)"
    />
  </article>
</template>
