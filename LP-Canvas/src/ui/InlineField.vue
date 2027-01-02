<script setup lang="ts">
import { tx } from '../i18n/core.ts'
import ParamSelect from './ParamSelect.vue'
import LoraPlus from './LoraPlus.vue'
import { plusKey } from '../flow/adapterMode'
import PromptShortcut from '../prompts/PromptShortcut.vue'
import AdaptiveMode from './AdaptiveMode.vue'
import { checkpointKey, hasCheckpointMode } from '../flow/checkpointMode'
import { showRanks } from './rankEditor'
import { rankKey } from '../flow/rankBudget'
import { canFollowPolicy, followsPolicy } from '../flow/acceleration'
import { computed, useId } from 'vue'
import { ChevronRight, Folder, Cable } from '@lucide/vue'
import ParameterMode from './ParameterMode.vue'
import SliderMode from './SliderMode.vue'
import IntervalMode from './IntervalMode.vue'
import { intervalSuffix, type IntervalState } from '../flow/intervals'
import StartMode from './StartMode.vue'
import ValidationMode from './ValidationMode.vue'
import { isValidation } from '../flow/validationMode'
import { startField } from '../flow/startMode'
import { isDuration } from '../flow/duration'
import { isStageEnd } from '../flow/dataStageUnits'
import { isUnit } from '../flow/parameterUnits'
import { isWarmup } from '../flow/warmup'
import VramPicker from './VramPicker.vue'
import { budgetKey, vramContext } from '../flow/vramPresets'
import { isSize, resolutionKey, mpKey, multiKey, stepKey } from '../flow/size'
import {
  commitField,
  editorText,
  fieldInput,
  fieldKeydown,
  rejection,
  setField,
  catalogFor,
} from '../flow/fields'
import { unavailability } from '../flow/parameterRows'
import { current, doc, readonly, select } from '../flow/editor'
import { specs, snapshot } from '../client'
import { display, label, inlineLabel, megapixels } from '../flow/labels'
import { acceptsDirectory } from '../flow/resources'
import type { Block, Field, Value } from '../flow/types'

const props = defineProps<{
  host: Block
  node: Block
  name: string
  field: Field
  interval?: IntervalState
  value: Value
  hint?: string
  placeholder?: string
  summary?: string
}>()
const emit = defineEmits<{ open: [] }>()
const id = useId()
const source = computed(() => props.node.id !== props.host.id)
const automatic = computed(() => followsPolicy(props.node, props.name, doc.value))
const showTier = computed(
  () => props.name === budgetKey && !!vramContext(doc.value, props.node, snapshot.value),
)
const caption = computed(() => props.field.editorLabel ?? label(props.name))
const shortCaption = computed(() => {
  if (props.host.kind === 'dataset' || props.host.kind === 'buckets') {
    if (props.name === stepKey) return tx('步长')
    if (props.name === 'data.buckets' && props.value) return tx('分桶')
  }
  if (props.host.kind === 'adapter' || props.host.kind === 'new_lora') {
    if (props.name === 'lora.rank') return 'Rank'
    if (props.name === 'lora.alpha') return 'Alpha'
  }
  return props.field.editorLabel ?? inlineLabel(props.name)
})
const accessibleName = computed(
  () =>
    caption.value +
    (source.value
      ? tx(' · 编辑来源「{0}」', props.node.label || specs.value[props.node.kind]?.title || props.node.kind)
      : tx(' · 节点内编辑')),
)
const blocked = computed(() =>
  props.name === 'runtime.compute_mode' ? unavailability(props.node, catalogFor(props.node)) : undefined,
)
const estimate = computed(() => (props.name === resolutionKey ? megapixels(Number(props.value)) : ''))
const tooltip = computed(() => {
  const size = estimate.value ? ' · ' + tx('像素上限 ≈ {0}', estimate.value) : ''
  const field = caption.value + size + ' · ' + (props.hint || tx(props.field.detail))
  if (!source.value) return field
  const n = props.node
  return tx('修改来源「{0}」的参数。{1}', n.label || specs.value[n.kind]?.title || n.kind, field)
})
function focus() {
  if (current.value?.id !== props.host.id) select(props.host.id)
}
function open() {
  focus()
  if (props.name === rankKey) showRanks(props.node, readonly.value)
  else emit('open')
}
function toggle() {
  focus()
  setField(props.node, props.name, !props.value)
}
</script>
<template>
  <div
    class="card-setting nodrag"
    :class="{ provided: source, 'prompt-line': name === 'sample.prompts' }"
    :data-param="name"
    :title="tooltip"
    @dblclick.stop
    @contextmenu.stop
  >
    <StartMode v-if="startField(name)" :node="node" compact />
    <SliderMode
      v-if="name === 'data.slider_mode' && node.kind === 'slider'"
      :node="node"
      compact
      @click.capture="focus"
    />
    <button
      v-else-if="field.path || (field.type === 'list' && name !== multiKey)"
      class="prop"
      :disabled="readonly && name !== rankKey"
      :aria-haspopup="name === rankKey ? 'dialog' : undefined"
      :aria-label="accessibleName"
      @click="open"
    >
      <span>{{ shortCaption }}</span>
      <b :class="{ missing: field.path && !summary }">
        {{
          summary ||
          (field.path ? (acceptsDirectory(name) ? tx('选择目录') : tx('选择文件')) : tx('未设置'))
        }}
      </b>
      <component :is="field.path ? Folder : ChevronRight" :size="13" />
    </button>
    <div v-else-if="name === plusKey" class="prop inline-setting">
      <LoraPlus
        :node="node"
        :field="field"
        :value="value"
        :id="id"
        :disabled="readonly"
        compact
        @focus="focus"
      />
    </div>
    <div v-else-if="isValidation(name)" class="prop inline-setting">
      <ValidationMode
        :node="node"
        :name="name"
        :control-id="id"
        :value="value"
        compact
        @focus="focus"
        @change="commitField(node, name, $event)"
      />
    </div>
    <div
      v-else-if="
        (name === 'runtime.adaptive_cache' && canFollowPolicy(node, name, doc)) ||
        (name === checkpointKey && hasCheckpointMode(node, name, catalogFor(node).fields))
      "
      class="prop inline-setting"
    >
      <label :for="id">{{ shortCaption }}</label>
      <AdaptiveMode
        :node="node"
        :field="name"
        :id="id"
        :disabled="readonly"
        :aria-label="accessibleName"
        @focus="focus"
      />
    </div>
    <button
      v-else-if="field.type === 'bool'"
      class="prop"
      :disabled="readonly"
      role="switch"
      :aria-label="accessibleName"
      :aria-checked="Boolean(value)"
      @click="toggle"
    >
      <span>{{ shortCaption }}</span>
      <i class="toggle" :class="{ on: value }" />
    </button>
    <div v-else class="prop inline-setting">
      <span v-if="isWarmup(name)" class="warmup-label">{{ tx('预热') }}</span>
      <ParameterMode v-if="isUnit(name)" :node="node" :name="name" compact />
      <label v-if="isStageEnd(name)" :for="id">{{ tx('结束') }}</label>
      <IntervalMode v-if="interval" :node="node" :interval="interval" compact />
      <VramPicker v-if="showTier" :node="node" compact @focus="focus" />
      <label
        v-else-if="!interval && name !== multiKey && (!isUnit(name) || isSize(name))"
        :for="field.choices.length ? undefined : id"
        :class="{ 'size-hint': isSize(name), 'size-estimate': isSize(name) && name !== mpKey }"
      >
        <Cable v-if="source && host.kind !== 'train'" :size="12" aria-hidden="true" />
        {{
          isSize(name)
            ? name === mpKey
              ? field.editorOnly
                ? tx('旧服务')
                : tx('上限')
              : estimate
            : shortCaption
        }}
      </label>
      <ParamSelect
        v-if="field.choices.length"
        :id="id"
        :aria-label="accessibleName"
        :disabled="readonly"
        :value="automatic ? '' : value"
        :title="automatic ? tx('预检时跟随加速策略选择') : display(value, name)"
        @focus="focus"
        @change="commitField(node, name, $event)"
      >
        <option v-if="canFollowPolicy(node, name, doc)" value="">{{ tx('跟随策略') }}</option>
        <option v-if="node.kind === 'train_stage' && name === 'training.schedule'" value="">
          {{ tx('随优化器') }}
        </option>
        <option
          v-for="item in field.choices"
          :key="String(item)"
          :value="item"
          :disabled="blocked?.has(String(item))"
        >
          {{ display(item, name) }}
        </option>
      </ParamSelect>
      <input
        v-else
        :key="name"
        :id="id"
        :aria-label="accessibleName"
        :type="field.type === 'str' || name === multiKey ? 'text' : 'number'"
        :class="{ 'size-input': isSize(name), 'multi-input': name === multiKey }"
        :placeholder="name === stepKey ? tx('自动') : placeholder"
        :step="name === stepKey || isSize(name) ? field.multiple_of || 'any' : 'any'"
        :min="isDuration(name) ? 1 : (field.minimum ?? undefined)"
        :max="field.maximum ?? undefined"
        :title="rejection(node, name) || (estimate ? tooltip : String(value ?? ''))"
        :aria-invalid="rejection(node, name) ? true : undefined"
        :value="name === stepKey && !value ? '' : editorText(value, name)"
        :disabled="readonly"
        @focus="focus"
        @keydown="fieldKeydown($event, node, name, name === stepKey && !value ? '' : value)"
        @input="fieldInput($event, node, name, value)"
        @change="commitField(node, name, $event)"
      />
      <label v-if="showTier" :for="id" :title="tx('显存预算 (GiB)')">GiB</label>
      <label v-if="interval && (interval.mode === 'both' || Number(value) <= 0)" :for="id">
        {{ intervalSuffix(name, value) }}
      </label>
    </div>
    <PromptShortcut
      v-if="name === 'sample.prompts' && node.kind === 'prompts'"
      :node="node"
      :value="value"
      :disabled="readonly"
      @select="focus"
    />
  </div>
</template>
<style scoped>
.card-setting {
  min-width: 0;
  cursor: default;
}
.prompt-line {
  display: flex;
  gap: 4px;
}
.prompt-line .prop {
  flex: 1;
}
.card-setting .prop {
  display: flex;
  align-items: center;
  border: 1px solid var(--node-field-line);
  white-space: nowrap;
  gap: 4px;
  justify-content: space-between;
}
.card-setting .prop :is(input, select, b) {
  font-size: inherit;
  font-weight: 550;
  font-variant-numeric: tabular-nums;
}
.card-setting .prop:is(:focus-within, :has(select:open)) {
  border-color: var(--a);
  background: var(--surface);
  box-shadow: var(--focus-ring);
}
.card-setting.provided .prop {
  box-shadow: inset 3px 0 var(--a);
}
.card-setting .prop > span,
.inline-setting > label {
  overflow: hidden;
  text-overflow: ellipsis;
  min-width: 0;
  max-width: 55%;
}
.card-setting .prop[role='switch'] > span {
  max-width: calc(100% - 36px);
}
.inline-setting > label {
  cursor: pointer;
  flex: none;
}
.inline-setting > label svg {
  vertical-align: -2px;
  color: var(--a);
}
.card-setting .inline-setting {
  gap: 2px;
  padding: 3px 4px 3px 6px;
}
.inline-setting :is(select, input) {
  color: var(--fg);
  background-color: transparent;
  border: 1px solid transparent;
  border-radius: var(--radius-xs);
  min-width: 0;
  width: 0;
  flex: 1;
  height: 25px;
  text-align: right;
  padding: 1px 2px;
  user-select: text;
}
.inline-setting select {
  padding-right: 0;
  text-align-last: right;
}
.inline-setting input {
  appearance: textfield;
}
.inline-setting input::-webkit-inner-spin-button {
  appearance: none;
}
.inline-setting select:is(:focus, :open) {
  border-color: transparent;
  background: transparent;
  box-shadow: none;
  outline: 0;
}
.inline-setting input:focus {
  border-color: var(--line);
  background-color: var(--surface);
  box-shadow: none;
  outline: 0;
}
.inline-setting :is(select, input):disabled {
  cursor: default;
}
.card-setting .inline-setting:has(.size-input) {
  container-type: inline-size;
  padding-inline: 4px 1px;
}
.inline-setting .size-hint {
  font-size: 11px;
  font-variant-numeric: tabular-nums;
}
.inline-setting .warmup-label {
  font-size: 11.5px;
  flex: none;
}
@container (max-width: 216px) {
  .inline-setting .size-hint svg {
    display: none;
  }
}
.inline-setting .multi-input {
  font-size: 11.5px;
  font-variant-numeric: tabular-nums;
}
.inline-setting .size-estimate::before {
  content: '≈';
}
.inline-setting .size-estimate {
  margin-inline-start: 4px;
}
@container (max-width: 198px) {
  .inline-setting .size-estimate {
    display: none;
  }
}
</style>
