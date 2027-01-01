<script setup lang="ts">
import { computed } from 'vue'
import { ChevronDown } from '@lucide/vue'
import ParamSelect from '../ui/ParamSelect.vue'
import PathPicker from '../ui/PathPicker.vue'
import { display, label } from '../flow/labels'
import { captionHint } from '../flow/captions'
import { snapshot } from '../client'
import { modelPaths, type PresetKind } from './bindings'
import type { Params, Value } from '../flow/types'
const props = defineProps<{ kind: PresetKind; params: Params }>()
const emit = defineEmits<{ change: [value: Params] }>()
const fields = computed(() => Object.values(snapshot.value.catalogs)[0].fields)
const value = (key: string) => props.params[key] ?? fields.value[key].default
const mode = computed(() => String(value('data.caption_format')))
const extension = computed(() => String(value('data.caption_extension')))
function set(key: string, value?: Value) {
  const params = { ...props.params }
  if (value === undefined || value === '') delete params[key]
  else params[key] = value
  emit('change', params)
}
function resetEmptyNumber(key: string, event: Event) {
  const input = event.target as HTMLInputElement
  if (!input.value && !input.validity.badInput) set(key)
}
const boolKeys = ['data.recursive', 'data.flip', 'data.alpha_mask', 'data.validation_only']
const parts = modelPaths.filter((key) => key !== 'model.root')
const partCount = computed(() =>
  parts.reduce((count, key) => {
    const p = props.params[key]
    return count + (Array.isArray(p) ? p.length : Number(!!p))
  }, 0),
)
const layout = computed(() => mode.value === 'layout_json')
const affixes = ['data.prefix', 'data.suffix']
const fileSummary = computed(() => {
  const items = mode.value === 'fixed' ? [] : [extension.value]
  if (!layout.value) {
    if (value('data.prefix')) items.push('已加前缀')
    if (value('data.suffix')) items.push('已加后缀')
  }
  return items.join(' · ') || '未设置'
})
const example = computed(() => {
  const content =
    mode.value === 'fixed'
      ? String(value('data.fixed_caption')).trim()
      : mode.value === 'tags'
        ? 'sky, clouds'
        : '云朵飘过天空'
  return (String(value('data.prefix')) + content + String(value('data.suffix'))).trim()
})
const trainingSummary = computed(() => {
  const active = boolKeys
    .filter((k) => value(k) && !(layout.value && k === 'data.flip'))
    .map((k) => label(k))
  if (!value('data.validation_only')) {
    if (!Number.isFinite(value('data.repeats')) || !Number.isFinite(value('data.weight')))
      return '请检查数值'
    active.unshift('重复 ' + value('data.repeats') + ' 次')
    if (value('data.weight') !== 1) active.push('损失 ×' + value('data.weight'))
  }
  return active.join(' · ')
})
</script>
<template>
  <template v-if="kind === 'model'">
    <div class="entry-field model-bindings">
      {{ label('model.root') }}
      <PathPicker
        field="model.root"
        :value="params['model.root']"
        paste-path
        @change="set('model.root', $event)"
      />
    </div>
    <p class="preset-note">选择管线目录，或展开下方设置单独指定分件。保存时不会下载模型。</p>
    <details class="preset-options">
      <summary>
        <ChevronDown :size="15" />
        分件与搜索目录
        <small>{{ partCount ? '已指定 ' + partCount + ' 个路径' : '选填' }}</small>
      </summary>
      <div class="entry-grid model-parts">
        <div v-for="key in parts" :key="key" class="entry-field">
          <span>{{ label(key) }}</span>
          <PathPicker :field="key" :value="params[key]" paste-path @change="set(key, $event)" />
        </div>
      </div>
    </details>
  </template>
  <template v-else>
    <div class="entry-field">
      <span>
        数据目录
        <small class="required-note">必填</small>
      </span>
      <PathPicker
        field="data.directory"
        control-label="数据目录"
        :value="params['data.directory']"
        paste-path
        @change="set('data.directory', $event)"
      />
    </div>
    <div class="entry-field">
      <span>{{ label('data.caption_format') }}</span>
      <ParamSelect
        aria-label="文本标签格式"
        :value="mode"
        @change="set('data.caption_format', ($event.target as HTMLSelectElement).value)"
      >
        <option
          v-for="choice in fields['data.caption_format'].choices"
          :key="String(choice)"
          :value="choice"
        >
          {{ display(choice) }}
        </option>
      </ParamSelect>
    </div>
    <p class="preset-note">{{ captionHint(mode, extension) }}</p>
    <div v-if="mode === 'fixed'" class="entry-field">
      <span>
        固定提示词
        <small class="required-note">必填</small>
      </span>
      <textarea
        aria-label="固定提示词"
        required
        rows="2"
        placeholder="输入所有图片共用的提示词"
        :value="String(value('data.fixed_caption'))"
        @input="set('data.fixed_caption', ($event.target as HTMLTextAreaElement).value)"
      />
    </div>
    <details class="preset-options">
      <summary>
        <ChevronDown :size="15" />
        {{ layout ? '标签文件' : mode === 'fixed' ? '前后缀' : '标签文件与前后缀' }}
        <small>{{ fileSummary }}</small>
      </summary>
      <div class="preset-body">
        <div v-if="mode !== 'fixed'" class="entry-field">
          <span>{{ label('data.caption_extension') }}</span>
          <ParamSelect
            aria-label="标签文件扩展名"
            :value="extension"
            @change="set('data.caption_extension', ($event.target as HTMLSelectElement).value)"
          >
            <option
              v-for="choice in fields['data.caption_extension'].choices"
              :key="String(choice)"
              :value="choice"
            >
              {{ display(choice) }}
            </option>
          </ParamSelect>
        </div>
        <template v-if="!layout">
          <div class="entry-grid">
            <div class="entry-field" v-for="key in affixes" :key="key">
              <span>{{ label(key) }}</span>
              <input
                :aria-label="label(key)"
                :value="params[key]"
                :placeholder="key === 'data.prefix' ? '例如 style, ' : '例如 , daylight'"
                @input="set(key, ($event.target as HTMLInputElement).value)"
              />
            </div>
          </div>
          <p class="preset-note">前后缀可以同时使用，逗号和空格需自行填写。</p>
          <p v-if="example && (value('data.prefix') || value('data.suffix'))" class="caption-example">
            {{ mode === 'fixed' ? '拼接结果' : '拼接示例' }}　
            <span>{{ example }}</span>
          </p>
        </template>
      </div>
    </details>
    <details class="preset-options">
      <summary>
        <ChevronDown :size="15" />
        读取与训练选项
        <small>{{ trainingSummary }}</small>
      </summary>
      <div class="preset-body">
        <div class="entry-grid">
          <div class="entry-field" v-for="key in ['data.repeats', 'data.weight']" :key="key">
            <span>{{ label(key) }}</span>
            <input
              type="number"
              :aria-label="label(key)"
              :min="fields[key].minimum ?? undefined"
              :max="fields[key].maximum ?? undefined"
              :step="fields[key].type === 'int' ? 1 : 'any'"
              :value="Number.isFinite(value(key)) ? value(key) : ''"
              :placeholder="String(fields[key].default)"
              @blur="resetEmptyNumber(key, $event)"
              @input="set(key, ($event.target as HTMLInputElement).valueAsNumber)"
            />
          </div>
        </div>
        <div class="entry-grid switches">
          <label v-for="key in boolKeys" :key="key">
            <input
              type="checkbox"
              :disabled="key === 'data.flip' && layout"
              :checked="key === 'data.flip' && layout ? false : Boolean(value(key))"
              @change="set(key, ($event.target as HTMLInputElement).checked)"
            />
            {{ label(key) }}
          </label>
        </div>
        <p v-if="value('data.validation_only')" class="preset-note">仅评估此目录的图片，不用于更新权重。</p>
      </div>
    </details>
  </template>
</template>
