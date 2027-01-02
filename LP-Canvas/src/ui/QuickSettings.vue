<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import ParamSelect from './ParamSelect.vue'
import KeyHint from './KeyHint.vue'
import { computed, ref, watch, nextTick } from 'vue'
import { Plus, ArrowUpRight } from '@lucide/vue'
import { specs } from '../client'
import { add, doc, focus } from '../flow/editor'
import { branchIndex, users } from '../flow/branches'
import { modelChain } from '../flow/graph'
import { dataStages, endEpoch, settingsText } from '../flow/dataStages'
import { epochRange, stepRange } from '../flow/dataTimeline'
import { effective } from '../flow/modules'
import { fieldOwner } from '../flow/preparation'
import { clearRejection, fieldsFor, setField, parsed, enabled } from '../flow/fields'
import { trackDraftInput } from '../flow/draftInput'
import { display, label } from '../flow/labels'
import { isSize, sizeKey, multiKey } from '../flow/size'
import ParameterMode from './ParameterMode.vue'
import { durationKey, isDuration } from '../flow/duration'
import SizeNote from './SizeNote.vue'
import { optionalSettings, inputPosition } from '../flow/parameterSections'
import { parameterSlot } from '../flow/parameterRows'
import { focusSetting, review, runTarget } from './setup'
import type { Block, Field } from '../flow/types'

const invalid = defineModel<boolean>('invalid', { required: true })
const errors = ref<Record<string, string>>({})
// Number inputs may still be focused when a sibling selector updates the graph.
// Keep uncommitted text until blur, including invalid entries the user is fixing.
const drafts = ref<Record<string, string>>({})
const runtime = computed(() => review.value.find((row) => row.node.kind === 'runtime')?.node)
const schedule = computed(() => review.value.find((row) => row.node.kind === 'data_schedule')?.node)
const windows = computed(() => dataStages(doc.value, schedule.value))
const canAttach = computed(() =>
  optionalSettings(doc.value, specs.value, runTarget.value).includes('runtime'),
)
const quick = ref<HTMLElement>()
async function attach() {
  const task = runTarget.value
  if (!task || !canAttach.value) return
  const child = add('runtime', inputPosition(doc.value, task, 'runtime'), {
    node: task.id,
    side: 'in',
    id: 'runtime',
  })
  if (!child) return
  focus.value = { fit: true }
  await nextTick()
  quick.value?.querySelector<HTMLSelectElement>('[data-setting="runtime.device"] select:enabled')?.focus()
}
type Setting = {
  slot: string
  stage?: number
  key: string
  field: Field
  node?: Block
  shared: boolean
  value: string
}
const controls = computed(() => {
  const task = runTarget.value
  const result: Setting[] = []
  if (!task) return result
  const values = (n: Block) => effective(doc.value, n, specs.value)
  const include = (host: Block | undefined, key: string, stage?: number) => {
    if (!host && !key.startsWith('runtime.') && key !== 'training.precision') return
    const node = host && fieldOwner(doc.value, host, key, specs.value)
    if (node && node.version !== specs.value[node.kind]?.version) return
    const field = fieldsFor(node ?? task)[key]
    if (!field || (key !== multiKey && !['int', 'float', 'str'].includes(field.type))) return
    if (node && !enabled(key, values(node), node.kind)) return
    const value = node?.params[key] ?? field.default
    result.push({
      key,
      stage,
      slot: (host?.id ?? '') + ':' + parameterSlot(key),
      field,
      node,
      value: String(value ?? ''),
      shared: !!node && (node.kind === 'value' || users(doc.value, node.id).length > 1),
    })
  }
  const find = (kind: string) => review.value.find((r) => r.node.kind === kind)?.node
  const data = find('dataset')
  if (data && !schedule.value) include(data, sizeKey(values(data)))
  if (task.kind === 'train') {
    const p = values(task)
    const stages = modelChain(doc.value, task.id).stages
    if (!stages.length && !schedule.value) include(task, durationKey(p))
    else stages.forEach((node, i) => include(node, durationKey(values(node)), i + 1))
    include(task, 'training.batch_size')
    include(task, 'training.gradient_accumulation_steps')
    include(runtime.value, 'runtime.device')
    include(runtime.value, 'training.precision')
  }
  return result
})
function clear() {
  errors.value = {}
  drafts.value = {}
  invalid.value = false
}
watch(() => runTarget.value?.id, clear)
function update(item: Setting, e: Event, typing = false) {
  const el = e.target as HTMLInputElement
  const node = item.node && branchIndex(doc.value).byId.get(item.node.id)
  if (!node || item.shared) return
  if (typing) {
    trackDraftInput(e)
    drafts.value[item.slot] = el.value
  }
  try {
    if (el.validity.badInput || !el.value.trim()) throw Error(tx('请填写有效值'))
    const v = parsed(el.value, item.field, item.key)
    delete errors.value[item.slot]
    if (!typing) {
      delete drafts.value[item.slot]
      if (String(v) !== item.value) setField(node, item.key, v)
      else clearRejection(node, item.key)
    }
  } catch (error) {
    errors.value[item.slot] = error instanceof Error ? error.message : tx('请检查参数')
  }
  invalid.value = Object.keys(errors.value).length > 0
}
function commit(item: Setting, e: KeyboardEvent) {
  if (e.isComposing) return
  e.preventDefault()
  if (Object.hasOwn(drafts.value, item.slot)) update(item, e)
}
function reset(item: Setting, e: KeyboardEvent) {
  if (!Object.hasOwn(drafts.value, item.slot) || e.isComposing) return
  e.preventDefault()
  delete drafts.value[item.slot]
  delete errors.value[item.slot]
  invalid.value = Object.keys(errors.value).length > 0
  const el = e.target as HTMLInputElement
  el.value = item.value
}
</script>
<template>
  <div ref="quick" class="quick" v-if="controls.length || schedule" :key="runTarget?.id">
    <div v-if="schedule" class="setting schedule">
      <button class="field-link" @click="focusSetting(schedule.id)">
        {{ tx('数据集排布') }}
        <ArrowUpRight :size="13" />
      </button>
      <div class="windows">
        <button
          v-for="row in windows"
          :key="row.stage.id"
          class="outline"
          @click="focusSetting(row.stage.id, row.unit)"
        >
          {{ row.unit === endEpoch ? epochRange(row.start, row.end) : stepRange(row.start, row.end) }}
          · {{ settingsText(doc, row.processor) }}
        </button>
        <small v-if="!windows.length">{{ tx('连接数据集阶段') }}</small>
      </div>
    </div>
    <div v-for="item in controls" :key="item.slot" class="setting" :data-setting="item.key">
      <button
        v-if="item.node"
        class="field-link"
        :title="item.shared ? tx('此参数已共享，前往来源节点修改') : tx('前往节点查看完整参数')"
        @click="focusSetting(item.node.id, item.key)"
      >
        {{
          item.stage ? tx('第 {0} 段', item.stage) : isDuration(item.key) ? tx('训练总量') : label(item.key)
        }}
        <small v-if="item.shared">{{ tx('共享') }}</small>
        <ArrowUpRight :size="13" />
      </button>
      <span v-else>{{ tx('{0} · 默认', label(item.key)) }}</span>
      <div class="setting-input" :class="{ 'size-control': isSize(item.key) || isDuration(item.key) }">
        <ParameterMode
          v-if="item.node && (isSize(item.key) || isDuration(item.key))"
          :name="item.key"
          :node="item.node"
          :disabled="item.shared || !!errors[item.slot]"
          compact
        />
        <ParamSelect
          v-if="item.field.choices.length"
          :aria-label="label(item.key)"
          :disabled="!item.node || item.shared"
          :value="item.value"
          @change="update(item, $event)"
        >
          <option v-for="v in item.field.choices" :key="String(v)" :value="String(v)">
            {{ display(v) }}
          </option>
        </ParamSelect>
        <input
          v-else
          :key="item.key"
          :aria-label="label(item.key)"
          :disabled="!item.node || item.shared"
          :type="item.key === multiKey ? 'text' : 'number'"
          :min="isDuration(item.key) ? 1 : (item.field.minimum ?? undefined)"
          :max="item.field.maximum ?? undefined"
          :step="item.field.multiple_of || (item.field.type === 'int' ? 1 : 'any')"
          :value="drafts[item.slot] ?? item.value"
          :aria-invalid="!!errors[item.slot]"
          @input="update(item, $event, true)"
          @blur="Object.hasOwn(drafts, item.slot) && update(item, $event)"
          @keydown.enter="commit(item, $event)"
          @keydown.esc="reset(item, $event)"
        />
      </div>
      <small v-if="errors[item.slot]" class="error" role="alert">
        {{ tx('{0}，按', errors[item.slot]) }}
        <KeyHint keys="Esc" />
        {{ tx('还原') }}
      </small>
      <small v-else-if="item.key === multiKey" class="multi-hint">
        {{ tx('每档用空格或逗号分隔，相同尺寸自动合并。') }}
      </small>
      <SizeNote
        v-else-if="item.node && isSize(item.key)"
        :node="item.node"
        :value="Number(drafts[item.slot] ?? item.value)"
      />
    </div>
  </div>
  <button v-if="canAttach" class="attach" @click="attach">
    <Plus :size="15" />
    {{ tx('添加并连接训练加速') }}
  </button>
</template>
<style scoped>
.quick {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px 16px;
}
.setting {
  font-size: 13px;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 5px;
  min-width: 0;
}
.setting-input {
  width: 100%;
}
.schedule {
  grid-column: span 2;
}
.windows {
  display: flex;
  flex-wrap: wrap;
  width: 100%;
  gap: 6px;
  max-height: 114px;
  overflow: auto;
}
.windows button {
  min-height: 34px;
  padding: 5px 10px;
  overflow-wrap: anywhere;
  white-space: normal;
}
.setting-input.size-control {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.size-control :deep(.parameter-mode.compact button) {
  padding-inline: 6px;
  min-height: 28px;
  font-size: 12px;
}
.setting .size-control input {
  flex: 1 0 75px;
  width: 0;
  padding-inline: 5px;
  appearance: textfield;
}
.setting .size-control input[type='text'] {
  flex-basis: 116px;
}
.multi-hint {
  color: var(--muted);
  line-height: 1.45;
}
.setting .size-control input::-webkit-inner-spin-button {
  appearance: none;
}
.setting :is(input, select) {
  width: 100%;
  min-width: 0;
  min-height: 34px;
}
.setting :disabled {
  opacity: 1;
  color: var(--muted);
  background: var(--raised);
}
.setting :is(.field-link, span) {
  display: flex;
  align-items: center;
  gap: 3px;
  min-height: 20px;
  white-space: normal;
  font-size: 13px;
  padding: 0;
}
.field-link svg,
.attach {
  color: var(--a);
}
.setting small {
  font-size: 11px;
}
.setting [aria-invalid='true'] {
  border-color: var(--error);
}
.attach {
  margin-top: 9px;
  font-size: 13px;
  padding: 5px 0;
}
@media (max-width: 620px) {
  .quick {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 9px 12px;
  }
}
</style>
